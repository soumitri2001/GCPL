import os
import os.path as osp
import shutil
import random
import argparse
import pandas as pd
import torch
import torchvision.transforms as torch_transforms
from torchvision.transforms.functional import InterpolationMode
from diffusion.datasets import get_target_dataset
from safetensors.torch import load_file

from comple import run_comple

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PLACEHOLDER_TOKENS = {
    'food' : 'food',
    'pets' : 'pet',
    'textures' : 'texture',
    'aircraft' : 'aircraft',
    'birds' : 'bird',
    'cars' : 'car',
    'fractal' : 'fractal',
    'flowers' : 'flower',
    'dogs' : 'dog',
    'colorectal' : 'tissue',
    'skin' : 'skin',
    'lungcolon' : 'tissue',
    'yoga' : 'posture',
    'insects' : 'insect',
    'seeds' : 'seed',
    'wikichurches_wc4' :  'architecture',
    'wikichurches_wc6' :  'architecture',
    'wikichurches_wc14' :  'architecture',
    'wikichurches_wcH' :  'architecture',
}

def set_seed(seed):
    '''set fixed seed'''
    random.seed(seed)
    torch.manual_seed(seed)

def arrange_dataset_by_label(dataset, idx_to_class):
    dset = {}
    for i, label in enumerate(dataset._labels):
        if label in idx_to_class.keys(): 
            '''may not be present since it is subset of class (distributed)'''
            cls_name = idx_to_class[label]
            if not cls_name in dset.keys():
                dset[cls_name] = []
            dset[cls_name].append(i)
    return dset

INTERPOLATIONS = {
    'bilinear': InterpolationMode.BILINEAR,
    'bicubic': InterpolationMode.BICUBIC,
    'lanczos': InterpolationMode.LANCZOS,
}

def _convert_image_to_rgb(image):
    return image.convert("RGB")

def get_transform(interpolation=InterpolationMode.BICUBIC, size=512):
    transform = torch_transforms.Compose([
        torch_transforms.Resize(size, interpolation=interpolation),
        torch_transforms.CenterCrop(size),
        _convert_image_to_rgb,
        torch_transforms.ToTensor(),
        torch_transforms.Normalize([0.5], [0.5])
    ])
    return transform

def center_crop_resize(img, interpolation=InterpolationMode.BILINEAR):
    transform = get_transform(interpolation=interpolation)
    return transform(img)


def prepare_support_set(args):
    img_dir = '.images_{}shot_seed{}/{}/'.format(args.n_shots, args.seed, args.dataset)
    if os.path.isdir(img_dir):
        return img_dir

    dataset = get_target_dataset(args.dataset, train=args.split == 'train', transform=None)
    idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}
    arranged_dataset = arrange_dataset_by_label(dataset, idx_to_class)

    for cls_name, indexes in arranged_dataset.items():
        if len(indexes) >= args.n_shots:
            sampled_items = random.sample(indexes, args.n_shots)
        else:
            sampled_items = random.choices(indexes, k=args.n_shots)

        cls_dir = osp.join(img_dir, cls_name)
        os.makedirs(cls_dir, exist_ok=True)
        for idx in sampled_items:
            image_path = str(dataset._image_files[idx])
            shutil.copy(image_path, cls_dir)

    return img_dir


'''
args to modify manually:
--dataset
--n_shots
--resolution
--seed (for multiple runs)
--num_vectors
'''


def main():
    parser = argparse.ArgumentParser()

    # dataset args
    parser.add_argument('--dataset', type=str, default='cars',
                        choices=['stl10', 'mnist', 'cifar10', 'caltech101', 'imagenet', 'objectnet', 
                        'dogs', 'food', 'pets', 'flowers', 'textures', 'aircraft', 'cars',
                        'birds', 'insects', 'fractal', 'posture',
                        'colorectal', 'skin', 'lungcolon', 'seeds',
                        'wikichurches_wc4', 'wikichurches_wc6', 'wikichurches_wc14', 'wikichurches_wcH'], 
                        help='Dataset to use')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'test'], help='Name of split')

    # few-shot args
    parser.add_argument('--n_shots', type=int, default=16, choices=[1, 2, 4, 5, 8, 16], help='Nos of samples for support set')
    
    # other args
    parser.add_argument('--seed', type=int, default=1, help='set random seed value')
    parser.add_argument('--interpolation', type=str, default='bicubic', help='Resize interpolation type')
    parser.add_argument('--resolution', type=int, default=512, choices=[128, 256, 512], help='image dimensions')
    parser.add_argument('--wt_dtype', type=str, default='f32', choices=['f16', 'f32'], help='weight datatype -- float16 or float32')

    # CoMPLe args
    parser.add_argument('--num_vectors', type=int, default=1, help='nos of vectors to learn for CoMPLe')
    parser.add_argument('--batch_size', type=int, default=4, help='training batch size for CoMPLe')
    parser.add_argument('--lrate', type=float, default=1e-3, help='learning rate for CoMPLe') # 5e-4
    parser.add_argument('--iters', type=int, default=4000, help='nos of training iterations for CoMPLe')

    # CoMPLe args (extra)
    parser.add_argument('--version', type=str, choices=['naive', 'mse_clr', 'mse_clr_mean', 'triplet', 'mse_infonce', 'cosine_infonce'], help='which version of CoMPLe to use')
    parser.add_argument('--suffix', type=str, default="comple", help='suffix for directory name -- both .cache and saved_embeds')
    parser.add_argument('--gamma', type=float, default=0.001, help='loss weighting hyperparam for CoMPLe')
    parser.add_argument('--temperature', type=float, default=0.1, help='temperature hyperparam for InfoNCE loss')
    parser.add_argument('--margin', type=float, default=0.2, help='margin hyperparam for triplet loss')

    # distributed training args -- divides into subsets of classes
    parser.add_argument('--n_workers', type=int, default=1, help='Number of workers to split the dataset across')
    parser.add_argument('--worker_idx', type=int, default=0, help='Index of worker to use') # 0-based indexing

    args = parser.parse_args()

    set_seed(args.seed)

    # setup templates
    template_file = pd.read_json('diffusion/templates.json')
    templates = template_file[args.dataset]['templates'][0]

    # sample support images once, then reuse the cache on later runs
    img_dir = prepare_support_set(args)

    classes = sorted(os.listdir(img_dir))

    # subset of classes, if distributed (SHOULD NOT BE USED!)
    assert args.worker_idx < args.n_workers, "incorrect subset indexes for gpu distribution"
    cls_subset = classes[args.worker_idx::args.n_workers] if args.n_workers > 1 else classes

    print('-' * 50)    
    print(f"==> Training on {len(cls_subset)} out of {len(classes)} classes on GPU index {args.worker_idx + 1} / {args.n_workers}")
    print('-' * 50)   

    # create output cache folder
    if args.version in ['naive', 'mse_clr', 'mse_clr_mean']:
        hyp = 'gamma={}'.format(args.gamma)
    elif args.version in ['mse_infonce', 'cosine_infonce']:
        hyp = 'tau={}'.format(args.temperature)
    else:
        hyp = 'margin={}'.format(args.margin)
    cache_dir = '.cache_{}/{}/{}/{}/{}shots_seed{}'.format(args.suffix, args.version, hyp, args.dataset, args.n_shots, args.seed)
    log_cache, embeds_cache = osp.join(cache_dir, 'logs'), osp.join(cache_dir, 'embeds')
    os.makedirs(log_cache, exist_ok=True)
    os.makedirs(embeds_cache, exist_ok=True)

    embeds_dir = 'saved_embeds/{}/{}/{}/{}/{}shots_seed{}'.format(args.suffix, args.version, hyp, args.dataset, args.n_shots, args.seed)

    placeholder_tokens, root_dirs = [], []
    for cls_name in cls_subset:
        root_dir = osp.join(img_dir, cls_name)
        root_dirs.append(root_dir)
        # create placeholder token string
        placeholder_token = "<" + cls_name.replace(' ', '&') + ">"
        # just another hard-coded rectification
        if '/' in placeholder_token:
            placeholder_token = placeholder_token.replace('/', '-')
        # print(f'class name: {cls_name} | token: {placeholder_token}')
        placeholder_tokens.append(placeholder_token)

    n_classes = len(placeholder_tokens)

    '''params to be passed for running CoMPLe script'''
    comple_params = {
        # current args
        'dataset' : args.dataset,
        'n_shots' : args.n_shots,
        'n_classes' : n_classes,
        'n_workers' : args.n_workers,
        'worker_idx' : args.worker_idx,
        'seed' : args.seed,
        'batch_size' : args.batch_size,
        'gamma' : args.gamma,
        'margin' : args.margin,
        'version' : args.version,
        'temperature' : args.temperature,
        'iters' : args.iters,
        'suffix' : args.suffix,
        'wt_dtype' : args.wt_dtype,

        # CoMPLe args
        'train_data_dirs' : "%".join(s for s in root_dirs),
        'placeholder_tokens' : "%".join(s for s in placeholder_tokens),
        'output_dir' : cache_dir,

        'templates' : templates,
        'num_vectors' : args.num_vectors,
        'initializer_token' : PLACEHOLDER_TOKENS[args.dataset] if args.dataset in PLACEHOLDER_TOKENS.keys() else 'object',
        'learning_rate' : args.lrate,
        'max_train_steps' : args.iters,
        'resolution' : args.resolution,
        'pretrained_model_name_or_path' : "CompVis/stable-diffusion-v1-4"
    }

    # call based on args.version -- CHANGE

    run_comple(new_args=comple_params)

    # final embedding save -- copy from cache/ to saved_embeds/
    os.makedirs(embeds_dir, exist_ok=True)
    for token_emb in os.listdir(embeds_cache):
        assert ".pth" in token_emb
        if 'ckpt' in token_emb:
            token_name, ckpt_itr = token_emb.split("-ckpt")[0], token_emb.split("-ckpt")[-1].split(".pth")[0]
            save_dest = osp.join(embeds_dir, f'ep_{ckpt_itr}')
        else:
            token_name = token_emb.split(".pth")[0]
            save_dest = osp.join(embeds_dir, 'ep_final')
        # if token_name not in token_list:
        #     continue
        os.makedirs(save_dest, exist_ok=True)
        emb_tensor = torch.load(osp.join(embeds_cache, token_emb))
        print(f'Copying to saved_embeds: token of embedding: {token_name} | shape of embedding: {emb_tensor.shape}')
        torch.save(emb_tensor, os.path.join(save_dest, token_name + ".pth"))        


'''
    interpolation = INTERPOLATIONS[args.interpolation]
    transform = get_transform(interpolation, args.resolution)
    dataset = get_target_dataset(args.dataset, train=args.split == 'train', transform=transform)

    idx_to_class = {v : k for k, v in dataset.class_to_idx.items()}
    
    # few-shot sampling from dataset
    arranged_dataset = arrange_dataset_by_label(dataset, idx_to_class)

    fewshot_dataset = {}

    for cls_name in arranged_dataset.keys():
        indexes = arranged_dataset[cls_name]
        if len(indexes) >= args.n_shots:
            sampled_items = random.sample(indexes, args.n_shots)
        else:
            # if repeat:
            sampled_items = random.choices(indexes, k=args.n_shots)
            # else:
            #     sampled_items = items
        fewshot_dataset[cls_name] = sampled_items


    print('-' * 50)    
    print(f"==> Training on {len(fewshot_dataset)} out of {len(dataset.class_to_idx)} classes on GPU index {args.worker_idx + 1} / {args.n_workers}")
    print('-' * 50)    
    
    # create run output folder
    sub_dir = f'tau{args.temperature}_{args.wt_dtype}_bs{args.batch_size}' if args.version == 'v3' else f'g{args.gamma}_{args.wt_dtype}_bs{args.batch_size}'
    dest_root = osp.join(f'./saved_embeds/{args.suffix}', sub_dir, f'{args.dataset}-{args.split}-{args.n_shots}shot')
    os.makedirs(dest_root, exist_ok=True)

    root_dirs, placeholder_tokens = [], []

    logging_dir = f'.cache_{args.suffix}/{args.dataset}/{sub_dir}/logs'
    embeds_dir = f'.cache_{args.suffix}/{args.dataset}/{sub_dir}/embeds'
    os.makedirs(logging_dir, exist_ok=True)
    os.makedirs(embeds_dir, exist_ok=True)
    
    # assuming fewshot_dataset contains support set indexes for each class that correspond to the original dataset 
    for i, cls_name in enumerate(fewshot_dataset.keys()):
        support_set_indexes = fewshot_dataset[cls_name]
        assert len(support_set_indexes) == args.n_shots

        # create cache folder to save support images -- all classes
        root_dir = f'.cache_{args.suffix}/{args.dataset}/images_{args.n_shots}shot_seed{args.seed}/{cls_name}'
        if not os.path.exists(root_dir):
            os.makedirs(root_dir)
            for idx in support_set_indexes:
                image_path = str(dataset._image_files[idx]) # path/to/files; change to _image_files for food/flowers/aircraft; _images for pets
                shutil.copy(image_path, root_dir)

        # print(f'current support set class: {cls_name} | len of support set: {len(os.listdir(root_dir))}')

        root_dirs.append(root_dir)

        # now placeholder token strings per class
        placeholder_token = "<" + cls_name.replace(' ', '&') + ">" 

        # just another hard-coded rectification
        if '/' in placeholder_token:
            placeholder_token = placeholder_token.replace('/', '-')

        placeholder_tokens.append(placeholder_token)
'''
        

    
    # move saved embeddings to different folder i.e. saved_embeds/{suffix} -- will give error!!
    # assert len(os.listdir(embeds_dir)) == len(fewshot_dataset) == len(placeholder_tokens)
    # for placeholder_token, embed_file in zip(sorted(placeholder_tokens), sorted(os.listdir(embeds_dir))):
    #     assert 'learned_embeds.safetensors' in embed_file
    #     saved_embedding = load_file(osp.join(embeds_dir, embed_file))
    #     embedding = saved_embedding[placeholder_token]
    #     print(f'token of embedding: {saved_embedding.keys()} | shape of embedding: {embedding.shape}')
    #     new_embed_path = osp.join(dest_root, f'{placeholder_token}.pth')
    #     torch.save(embedding, new_embed_path)
    #     print(f'embedding of {placeholder_token} saved at {new_embed_path}!!')


if __name__ == '__main__':
    main()