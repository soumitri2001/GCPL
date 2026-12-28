#!/usr/bin/env python
# coding=utf-8
# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

import argparse
import logging
import math
import os
import random
import shutil
import warnings
from pathlib import Path
import pandas as pd
import numpy as np
import PIL
import safetensors
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder

# TODO: remove and import from diffusers.utils when the new version of diffusers is released
from packaging import version
from PIL import Image
from torch.utils.data import Dataset, ConcatDataset
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import CLIPTextModel, CLIPTokenizer

import diffusers
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    DiffusionPipeline,
    DPMSolverMultistepScheduler,
    StableDiffusionPipeline,
    UNet2DConditionModel,
)
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version, is_wandb_available
from diffusers.utils.import_utils import is_xformers_available


# if is_wandb_available():
#     import wandb

if version.parse(version.parse(PIL.__version__).base_version) >= version.parse("9.1.0"):
    PIL_INTERPOLATION = {
        "linear": PIL.Image.Resampling.BILINEAR,
        "bilinear": PIL.Image.Resampling.BILINEAR,
        "bicubic": PIL.Image.Resampling.BICUBIC,
        "lanczos": PIL.Image.Resampling.LANCZOS,
        "nearest": PIL.Image.Resampling.NEAREST,
    }
else:
    PIL_INTERPOLATION = {
        "linear": PIL.Image.LINEAR,
        "bilinear": PIL.Image.BILINEAR,
        "bicubic": PIL.Image.BICUBIC,
        "lanczos": PIL.Image.LANCZOS,
        "nearest": PIL.Image.NEAREST,
    }
# ------------------------------------------------------------------------------


# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
# check_min_version("0.22.0.dev0")

logger = get_logger(__name__)
dtypes = {
    'f16' : torch.float16,
    'f32' : torch.float32
}


def save_progress(text_encoder, placeholder_tokens, placeholder_token_ids, accelerator, args, save_path, steps, safe_serialization=True, is_ckpt=False):
    logger.info("Saving embeddings")
    assert len(placeholder_tokens) == len(placeholder_token_ids)

    for token, token_id in zip(placeholder_tokens, placeholder_token_ids):
        learned_embeds = (
            accelerator.unwrap_model(text_encoder)
            .get_input_embeddings()
            .weight[token_id]
        )
        
        out_path = save_path.format(token, steps) if is_ckpt else save_path.format(token)
            
        torch.save(learned_embeds.detach().cpu(), out_path)


def parse_args(new_args: dict):
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    
    for arg, val in new_args.items():
        parser.add_argument(f'--{arg}', type=type(val), default=val)
    
    print('>>> new args loaded!')

    '''the commented out params are passed within new_args'''

    parser.add_argument(
        "--save_steps",
        type=int,
        default=200,
        help="Save learned_embeds.bin every X updates steps.",
    )
    parser.add_argument(
        "--save_as_full_pipeline",
        action="store_true",
        help="Save the complete stable diffusion pipeline.",
    )
    # parser.add_argument(
    #     "--num_vectors",
    #     type=int,
    #     default=1,
    #     help="How many CoMPLe vectors shall be used to learn the concept.",
    # )

    # new arg -- templates
    # parser.add_argument(
    #     "--templates",
    #     type=str,
    #     default=None,
    #     required=False,
    #     help='prompt template; if not provided it default resorts to imagenet templates'
    # )

    # parser.add_argument(
    #     "--pretrained_model_name_or_path",
    #     type=str,
    #     default='CompVis/stable-diffusion-v1-4',
    #     required=True,
    #     help="Path to pretrained model or model identifier from huggingface.co/models.",
    # )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="Pretrained tokenizer name or path if not the same as model_name",
    )

    # parser.add_argument(
    #     "--train_data_dir", type=str, default=None, required=True, help="A folder containing the training data."
    # )
    # parser.add_argument(
    #     "--placeholder_token",
    #     type=str,
    #     default=None,
    #     required=True,
    #     help="A token to use as a placeholder for the concept.",
    # )
    # parser.add_argument(
    #     "--initializer_token", type=str, default=None, required=True, help="A token to use as initializer word."
    # )
    parser.add_argument("--learnable_property", type=str, default="object", help="Choose between 'object' and 'style'")
   
    parser.add_argument("--repeats", type=int, default=1, help="How many times to repeat the training data.")
    
    # parser.add_argument(
    #     "--output_dir",
    #     type=str,
    #     default="comple-model",
    #     help="The output directory where the model predictions and checkpoints will be written.",
    # )
    # parser.add_argument("--seed", type=int, default=1, help="A seed for reproducible training.")
    # parser.add_argument(
    #     "--resolution",
    #     type=int,
    #     default=512,
    #     help=("The resolution for input images, all the images in the train/validation dataset will be resized to this resolution"),
    # )
    
    parser.add_argument(
        "--center_crop", action="store_true", help="Whether to center crop images before resizing to resolution."
    )
    # parser.add_argument(
    #     "--batch_size", type=int, default=16, help="Batch size (per device) for the training dataloader."
    # )
    parser.add_argument("--num_train_epochs", type=int, default=100)
    # parser.add_argument(
    #     "--max_train_steps",
    #     type=int,
    #     default=1000,
    #     help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    # )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=4,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    # parser.add_argument(
    #     "--learning_rate",
    #     type=float,
    #     default=1e-4,
    #     help="Initial learning rate (after the potential warmup period) to use.",
    # )
    parser.add_argument(
        "--scale_lr",
        type=bool,
        default=True,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=10, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default="no",
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose"
            "between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >= 1.10."
            "and an Nvidia Ampere GPU."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_false",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        help="A prompt that is used during validation to verify that the model is learning.",
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=4,
        help="Number of images that should be generated during validation with `validation_prompt`.",
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=100,
        help=(
            "Run validation every X steps. Validation consists of running the prompt"
            " `args.validation_prompt` multiple times: `args.num_validation_images`"
            " and logging the images."
        ),
    )
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=None,
        help=(
            "Deprecated in favor of validation_steps. Run validation every X epochs. Validation consists of running the prompt"
            " `args.validation_prompt` multiple times: `args.num_validation_images`"
            " and logging the images."
        ),
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=1000,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints are only suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    # xformers never enabled
    parser.add_argument(
        "--enable_xformers_memory_efficient_attention", action="store_true", help="Whether or not to use xformers."
    )
    parser.add_argument(
        "--no_safe_serialization",
        action="store_true",
        help="If specified save the checkpoint not in `safetensors` format, but in original PyTorch format instead.",
    )

    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    if args.train_data_dirs is None:
        raise ValueError("You must specify a train data directory.")

    return args


class CompleDataset(Dataset):
    def __init__(
        self,
        data_root,
        tokenizer,
        templates,
        placeholder_token,
        learnable_property="object",  # [object, style]
        size=512,
        repeats=1,
        interpolation="bicubic",
        flip_p=0.5,
        set="train",
        center_crop=False,
    ):
        self.data_root = data_root
        self.tokenizer = tokenizer
        self.learnable_property = learnable_property
        self.size = size
        self.placeholder_token = placeholder_token
        self.center_crop = center_crop
        self.flip_p = flip_p

        self.image_paths = [os.path.join(self.data_root, file_path) for file_path in os.listdir(self.data_root)]

        self.num_images = len(self.image_paths)
        self._length = self.num_images

        if set == "train":
            self._length = self.num_images * repeats

        self.interpolation = {
            "linear": PIL_INTERPOLATION["linear"],
            "bilinear": PIL_INTERPOLATION["bilinear"],
            "bicubic": PIL_INTERPOLATION["bicubic"],
            "lanczos": PIL_INTERPOLATION["lanczos"],
        }[interpolation]

        self.templates = templates 
        self.flip_transform = transforms.RandomHorizontalFlip(p=self.flip_p)

    def __len__(self):
        return self._length

    def __getitem__(self, i):
        example = {}
        image = Image.open(self.image_paths[i % self.num_images])

        if not image.mode == "RGB":
            image = image.convert("RGB")

        placeholder_string = self.placeholder_token
        text = random.choice(self.templates).format(placeholder_string)

        example["input_ids"] = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=self.tokenizer.model_max_length,
            return_tensors="pt",
        ).input_ids[0]

        # default to score-sde preprocessing
        img = np.array(image).astype(np.uint8)

        if self.center_crop:
            crop = min(img.shape[0], img.shape[1])
            (
                h,
                w,
            ) = (
                img.shape[0],
                img.shape[1],
            )
            img = img[(h - crop) // 2 : (h + crop) // 2, (w - crop) // 2 : (w + crop) // 2]

        image = Image.fromarray(img)
        image = image.resize((self.size, self.size), resample=self.interpolation)

        image = self.flip_transform(image)
        image = np.array(image).astype(np.uint8)
        image = (image / 127.5 - 1.0).astype(np.float32)

        example["pixel_values"] = torch.from_numpy(image).permute(2, 0, 1)
        return example


'''main function to run CoMPLe'''

def run_comple(new_args: dict):
    args = parse_args(new_args)

    logging_dir = os.path.join(args.output_dir, 'logs')
    embeds_save_dir = os.path.join(args.output_dir, 'embeds')
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Load tokenizer
    tokenizer = CLIPTokenizer.from_pretrained(args.pretrained_model_name_or_path, subfolder="tokenizer")

    # Load scheduler and models
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    text_encoder = CLIPTextModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision
    )
    vae = AutoencoderKL.from_pretrained(args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision)
    unet = UNet2DConditionModel.from_pretrained(args.pretrained_model_name_or_path, subfolder="unet", revision=args.revision)

    '''adding placeholder tokens in tokenizer vocab'''

    # extract placeholder tokens from the list of tokens passed in args
    placeholder_tokens = list(args.placeholder_tokens.split('%'))
    assert len(placeholder_tokens) == args.n_classes

    # assuming just one-vector per class
    assert args.num_vectors == 1, ValueError("current version of CoMPLe supports only 1 vector per class!")
    num_added_tokens = tokenizer.add_tokens(placeholder_tokens)

    if num_added_tokens != args.n_classes:
        raise ValueError(f"ERROR!! Could add only {num_added_tokens} out of {args.n_classses} class tokens")
    else:
        print(f"Succesfully added {num_added_tokens} out of {args.n_classes} class tokens to tokenizer!!")

    # Convert the initializer_token, placeholder_token to ids
    token_ids = tokenizer.encode(args.initializer_token, add_special_tokens=False)
    # Check if initializer_token is a single token or a sequence of tokens
    if len(token_ids) > 1:
        raise ValueError("The initializer token must be a single token.")

    initializer_token_id = token_ids[0]
    placeholder_token_ids = tokenizer.convert_tokens_to_ids(placeholder_tokens)

    # print("DEBUG!! placeholder tokens:", placeholder_tokens)
    # print("DEBUG!! placeholder token ids:", placeholder_token_ids)

    # Resize the token embeddings as we are adding new special tokens to the tokenizer
    text_encoder.resize_token_embeddings(len(tokenizer))

    # Initialise the newly added placeholder tokens with the embeddings of the initializer token
    token_embeds = text_encoder.get_input_embeddings().weight.data
    with torch.no_grad():
        for token_id in placeholder_token_ids:
            token_embeds[token_id] = token_embeds[initializer_token_id].clone()
            # add gaussian noise to these tokens -- CoMPLe
            token_embeds[token_id] += torch.randn_like(token_embeds[token_id]) * 0.5

    # Freeze vae and unet
    vae.requires_grad_(False)
    unet.requires_grad_(False)

    # Freeze all parameters except for the token embeddings in text encoder
    text_encoder.text_model.encoder.requires_grad_(False)
    text_encoder.text_model.final_layer_norm.requires_grad_(False)
    text_encoder.text_model.embeddings.position_embedding.requires_grad_(False)

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers
            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warn("xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details.")
            unet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.batch_size * accelerator.num_processes
        )

    # Initialize the optimizer
    optimizer = torch.optim.AdamW(
        text_encoder.get_input_embeddings().parameters(),  # only optimize the embeddings
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # Prompt template
    assert args.templates is not None
    templates = [args.templates]

    '''iterate across all classes to get each sub-dataset'''

    train_data_dirs = list(args.train_data_dirs.split("%"))
    assert len(train_data_dirs)  == args.n_classes == len(placeholder_tokens)

    # Dataset and DataLoaders creation
    train_dataset = []
    for i in range(args.n_classes):
        dataset = CompleDataset(
            data_root=train_data_dirs[i],
            tokenizer=tokenizer,
            templates=templates,
            size=args.resolution,
            placeholder_token=tokenizer.convert_ids_to_tokens(placeholder_token_ids[i]),
            repeats=args.repeats,
            learnable_property=args.learnable_property,
            center_crop=args.center_crop,
            set="train",
        )
        train_dataset.append(dataset)

    train_dataset = ConcatDataset(train_dataset)

    train_dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.dataloader_num_workers
    )

    # '''DEBUG'''
    # print("Length of dataloader: ", len(train_dataloader))
    # for ii, batch in enumerate(train_dataloader):
    #     cls_ids_in_batch = batch['input_ids'][batch['input_ids'] > 49407]
    #     print(f"\nBatch {ii+1}: {cls_ids_in_batch} | {torch.unique(cls_ids_in_batch).shape[0]}")
    # exit(0)

    if args.validation_epochs is not None:
        args.validation_steps = args.validation_epochs * len(train_dataset)

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
    )

    # Prepare everything with our `accelerator`.
    text_encoder, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        text_encoder, optimizer, train_dataloader, lr_scheduler
    )

    # For mixed precision training we cast all non-trainable weigths (vae, non-lora text_encoder and non-lora unet) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    assert args.wt_dtype in dtypes.keys()
    weight_dtype = dtypes[args.wt_dtype] # torch.float32 or torch.float16

    # Move vae and unet to device and cast to weight_dtype
    unet.to(accelerator.device, dtype=weight_dtype)
    vae.to(accelerator.device, dtype=weight_dtype)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
   
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        accelerator.init_trackers("comple", config=vars(args))

    # Train!
    total_batch_size = args.batch_size * accelerator.num_processes * args.gradient_accumulation_steps
    
    global_step, first_epoch, initial_global_step = 0, 0, 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    if args.version in ['naive', 'mse_clr', 'mse_clr_mean']:
        expt_logs = {"pos_loss" : [], "neg_loss" : [], "total_loss" : []}

    elif args.version in ['triplet', 'mse_infonce', 'cosine_infonce']:
        expt_logs = {"total_loss" : []}

    # keep original embeddings as reference
    orig_embeds_params = accelerator.unwrap_model(text_encoder).get_input_embeddings().weight.data.clone()
    
    ### training loop begins here ###
    for epoch in range(first_epoch, args.num_train_epochs):
        text_encoder.train()
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(text_encoder):

                # Convert images to latent space
                latents = vae.encode(batch["pixel_values"].to(dtype=weight_dtype)).latent_dist.sample().detach()
                latents = latents * vae.config.scaling_factor

                # Sample noise that we'll add to the latents -- this is GT
                noise = torch.randn_like(latents) # [B, 4, 64, 64]
                bsz = latents.shape[0]
                # Sample a random timestep for each image
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
                timesteps = timesteps.long()

                # Add noise to the latents according to the noise magnitude at each timestep
                # (this is the forward diffusion process)
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps) # [B, 4, 64, 64]

                # Get the text embedding for conditioning
                encoder_hidden_states = text_encoder(batch["input_ids"])[0].to(dtype=weight_dtype) # [B, 1, 77, 768]

                '''different CoMPLe variations -- for all we consider negative prompts drawn from the batch'''

                if args.version == 'naive': # naive version, multiple prompts denoise multiple instances; hyperparam: gamma
                    
                    # Predict the noise residual
                    model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                    all_pairs_mse = torch.zeros((bsz, bsz)).to(accelerator.device) 
                    for i in range(bsz):
                        for j in range(bsz):
                            all_pairs_mse[i, j] += F.mse_loss(model_pred[i, :, :, :].float(), noise[j, :, :, :].float(), reduction='mean')
                    
                    mask = torch.eye(bsz, dtype=bool)
                    pos_pair_loss = torch.mean(all_pairs_mse[mask])
                    neg_pair_loss = torch.mean(all_pairs_mse[~mask])
                    
                    # CoMPLe loss
                    loss = pos_pair_loss - args.gamma * neg_pair_loss


                elif args.version == 'mse_clr': # basic version (Feng); multiple prompts denoise the same instance; hyperparam: gamma
                    
                    pos_pair_loss, neg_pair_loss = 0.0, 0.0
                    for i in range(bsz):
                        pos, neg = 0.0, 0.0                        
                        for j in range(bsz):
                            model_pred_ij = unet(noisy_latents[i].unsqueeze(0), timesteps[i].unsqueeze(0), encoder_hidden_states[j].unsqueeze(0)).sample                        
                            mse_ij = F.mse_loss(model_pred_ij.squeeze(0).float(), noise[i].float(), reduction='mean')
                            if j == i:
                                pos = pos + mse_ij
                            else:
                                neg = neg + mse_ij

                        pos_pair_loss = pos_pair_loss + pos
                        neg_pair_loss = neg_pair_loss + (neg / (args.n_classes - 1)) # mean of negative losses

                    loss = (pos_pair_loss - args.gamma * neg_pair_loss) / bsz


                elif args.version == 'mse_clr_mean': # negative = mean of all negatives; contrastive loss; hyperparam: gamma
                    
                    pos_pair_loss, neg_pair_loss = 0.0, 0.0
                    for i in range(bsz):
                        pos_noise, neg_noises = torch.zeros_like(noisy_latents[i]).to(accelerator.device), torch.zeros_like(noisy_latents[i]).to(accelerator.device)
                        for j in range(bsz):
                            pred_ij = unet(noisy_latents[i].unsqueeze(0), timesteps[i].unsqueeze(0), encoder_hidden_states[j].unsqueeze(0)).sample
                            if j != i: # negatives
                                neg_noises += pred_ij.squeeze(0)
                            else: # positive
                                pos_noise += pred_ij.squeeze(0)

                        mean_neg_noise = neg_noises / (args.n_classes - 1)
                        pos_pair_loss = pos_pair_loss + F.mse_loss(pos_noise.float(), noise[i].float(), reduction='mean')
                        neg_pair_loss = neg_pair_loss + F.mse_loss(mean_neg_noise.float(), noise[i].float(), reduction='mean')

                    loss = (pos_pair_loss - args.gamma * neg_pair_loss) / bsz


                elif args.version == 'triplet': # triplet margin loss; negative = mean of all negatives; hyperparam: margin, gamma

                    loss = 0.0
                    for i in range(bsz):
                        pos_noise, neg_noises = torch.zeros_like(noisy_latents[i]).to(accelerator.device), torch.zeros_like(noisy_latents[i]).to(accelerator.device)
                        for j in range(bsz):
                            pred_ij = unet(noisy_latents[i].unsqueeze(0), timesteps[i].unsqueeze(0), encoder_hidden_states[j].unsqueeze(0)).sample
                            if j != i: # negatives
                                neg_noises += pred_ij.squeeze(0)
                            else: # positive
                                pos_noise += pred_ij.squeeze(0)

                        mean_neg_noise = neg_noises / (args.n_classes - 1)
                        loss += F.triplet_margin_loss(
                            anchor=noise[i].flatten().float(),
                            positive=pos_noise.flatten().float(),
                            negative=mean_neg_noise.flatten().float(),
                            margin=args.margin
                            )

                    loss = loss / bsz


                elif args.version == 'mse_infonce': # inverse of mse used for InfoNCE; hyperparam: temperature

                    loss, EPS = 0.0, 1e-5 
                    for i in range(bsz):
                        pos_loss, neg_losses = 0.0, 0.0
                        
                        for j in range(bsz):
                            model_pred_ij = unet(noisy_latents[i].unsqueeze(0), timesteps[i].unsqueeze(0), encoder_hidden_states[j].unsqueeze(0)).sample                        
                            mse_ij = F.mse_loss(model_pred_ij.squeeze(0).float(), noise[i].float(), reduction='mean')
                            exp_inverse_mse = torch.exp(args.temperature / (mse_ij + EPS))
                            
                            if j == i:
                                pos_loss += exp_inverse_mse
                            else:
                                neg_losses += exp_inverse_mse
                        
                        loss += -torch.log(pos_loss / (pos_loss + neg_losses)) 
                        
                    loss = loss / bsz


                elif args.version == 'cosine_infonce': # flatten --> normalise --> cosine similarity based InfoNCE; hyperparam: temperature

                    loss = 0.0
                    for i in range(bsz):
                        pos_loss, neg_losses = 0.0, 0.0
                        
                        for j in range(bsz):
                            model_pred_ij =  unet(noisy_latents[i].unsqueeze(0), timesteps[i].unsqueeze(0), encoder_hidden_states[j].unsqueeze(0)).sample 
                            
                            norm_pred, norm_gt = F.normalize(torch.flatten(model_pred_ij.float()), dim=0), F.normalize(torch.flatten(noise[i].float()), dim=0)
                            cos_sim = torch.exp(norm_pred @ norm_gt / args.temperature)

                            if j == i:
                                pos_loss += cos_sim
                            else:
                                neg_losses += cos_sim

                        loss += - torch.log(pos_loss / (pos_loss + neg_losses))
                    
                    loss = loss / bsz


                else:
                    raise NotImplementedError(f"Version {args.version} not implemented!")
                
                # loss.backward()
                accelerator.backward(loss)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                # push losses into logs
                expt_logs['total_loss'].append(loss.detach().item())

                if args.version in ['naive', 'mse_clr', 'mse_clr_mean']:
                    expt_logs['neg_loss'].append(neg_pair_loss.detach().item())
                    expt_logs['pos_loss'].append(pos_pair_loss.detach().item())

                # Let's make sure we don't update any embedding weights besides the newly added token
                index_no_updates = torch.ones((len(tokenizer),), dtype=torch.bool)
                index_no_updates[min(placeholder_token_ids) : max(placeholder_token_ids) + 1] = False

                with torch.no_grad():
                    accelerator.unwrap_model(text_encoder).get_input_embeddings().weight[
                        index_no_updates
                    ] = orig_embeds_params[index_no_updates]

            # Checks if the accelerator has performed an optimization step behind the scenes
            # print("Epoch:", epoch, "| Step:", step, "| [DEBUG] sync_gradients:", accelerator.sync_gradients)

            if accelerator.sync_gradients:
                progress_bar.update(1)

                global_step += 1
                if global_step % args.save_steps == 0:
                    weight_name = "{}.pth"
                    save_path = os.path.join(embeds_save_dir, weight_name)
                    save_progress(
                        text_encoder,
                        placeholder_tokens,
                        placeholder_token_ids,
                        accelerator,
                        args,
                        save_path,
                        global_step,
                        safe_serialization=not args.no_safe_serialization,
                        is_ckpt=False
                    )
                    pd.DataFrame(expt_logs).to_csv(os.path.join(args.output_dir, 'loss_logs.csv'), index=False)

                # save checkpoint 
                if global_step % args.checkpointing_steps == 0:
                    weight_name = "{}-ckpt{}.pth"
                    save_path = os.path.join(embeds_save_dir, weight_name)
                    save_progress(
                        text_encoder,
                        placeholder_tokens,
                        placeholder_token_ids,
                        accelerator,
                        args,
                        save_path,
                        global_step,
                        safe_serialization=not args.no_safe_serialization,
                        is_ckpt=True
                    )

            if args.version in ['naive', 'mse_clr', 'mse_clr_mean']:
                logs = {"loss": loss.detach().item(), "P_loss": pos_pair_loss.detach().item(),"N_loss": neg_pair_loss.detach().item(),  "lr": lr_scheduler.get_last_lr()[0]}

            elif args.version in ['triplet', 'mse_infonce', 'cosine_infonce']:
                logs = {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}

            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break
    
    # save trained embedding
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:    
        # Save the newly trained embeddings
        weight_name = "{}.pth"
        save_path = os.path.join(embeds_save_dir, weight_name)
        save_progress(
            text_encoder,
            placeholder_tokens,
            placeholder_token_ids,
            accelerator,
            args,
            save_path,
            global_step,
            safe_serialization=not args.no_safe_serialization,
            is_ckpt=False
        )


    # save expt logs
    pd.DataFrame(expt_logs).to_csv(os.path.join(args.output_dir, 'loss_logs.csv'), index=False)

    accelerator.end_training()


if __name__ == "__main__":
    run_comple()