import torch as t
from torch import optim
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from dataset import split_dataset, Custom_Collator
from model import Generator, Discriminator, weight_initializer
from colorimetry_lib import denormalize_lab, LAB_2_RGB, image_builder
from metrics import ImageComparison, LossFunc

import os
import matplotlib.pyplot as plt
from typing import Optional


def train_one_epoch(generator: Generator, discriminator: Discriminator, dataloader: DataLoader, optimizer_g: t.optim.Optimizer, optimizer_d: t.optim.Optimizer, loss_func: LossFunc, 
                    device: t.device | str, dtype: Optional[t.dtype] = None, max_grad_norm:float = 1.0) -> dict[str, float]:
    """
    Trains Generator and Discriminator for one complete epoch.

    Training is performed in the normalized Lab representation.

    Generator:[L_gray, ab_gray] -> Generator -> [L_gray, ab_pred]

    Target:
        [L_gray, ab_rgb]

    The Discriminator receives:
        Real: [L_gray, ab_rgb]
        Fake: [L_gray, ab_pred]

   """

    generator.train()
    discriminator.train()

    image_comparison = ImageComparison()

    total_g_loss = 0.0
    total_d_loss = 0.0
    total_rec_loss = 0.0
    total_mae = 0.0
    total_delta_e76 = 0.0
    total_samples = 0

    for batch in dataloader:
        # Lab representation of Grayscale Image 
        lab_img = image_builder(batch["rgb"], device=device)
        L_gray = lab_img["L_gray"]
        ab_gray = lab_img["ab_gray"]

        ab_rgb = lab_img["ab_rgb"]

        batch_size = L_gray.shape[0]

        # Constructing the conditional Lab input and target.
        input_lab = t.cat([L_gray.unsqueeze(1), ab_gray], dim=1)
        target_lab = t.cat([L_gray.unsqueeze(1), ab_rgb], dim=1)


        # ========== Training Discriminator =============
        optimizer_d.zero_grad(set_to_none=True)

        with t.no_grad(): # Using t.no_grad so that Generator's initial computation graph does not get disturbed. Also, not using t.inference_mode as it is for inference (val/test).
            with t.autocast(device_type=device, dtype=dtype):
                f_lab = generator(input_lab)
        
        with t.autocast(device_type=device, dtype=dtype):
            r_score = discriminator(target_lab)
            f_score = discriminator(f_lab.detach().requires_grad_(False) )
        
        d_loss = loss_func.discriminator_lsgan_loss(real_score=r_score, fake_score=f_score) # FP32 precision for ACTUAL loss

        d_loss.backward()
        t.nn.utils.clip_grad_norm_(discriminator.parameters(), max_norm=max_grad_norm) # Clipping Gradient Norm to 1.0
        optimizer_d.step()

        # ======= Training Generator ===========
        optimizer_g.zero_grad(set_to_none=True)

        # Recomputing Generator output so that a fresh computation graph is available for the Generator update.
        with t.autocast(device_type=device, dtype=dtype):
            f_lab = generator(input_lab)
            f_score = discriminator(f_lab)

        g_loss = loss_func(fake_score=f_score, pred=f_lab, target=target_lab) # FP32 precision for ACTUAL loss

        g_loss.backward()
        t.nn.utils.clip_grad_norm_(generator.parameters(), max_norm=max_grad_norm)
        optimizer_g.step()


        # Reconstruction loss for logging.
        # This is the same reconstruction component used by LossFunc, without the LSGAN Loss component or lambda weighting.
        with t.no_grad():
            f_lab_f32 = f_lab.detach().float()
            target_lab_f32 = target_lab.detach().float()
            rec_loss = loss_func.reconstruction_loss(pred=f_lab_f32, target=target_lab_f32)

            # Metrics are calculated in ACTUAL CIELAB units.
            # The model operates on normalized Lab, Thus denormalizing before computing Lab-space metrics such as DeltaE76.
            f_lab_unnormal = denormalize_lab(f_lab.detach())
            target_lab_unnormal = denormalize_lab(target_lab)

            mae = (3/2) * image_comparison.mae(f_lab_unnormal,target_lab_unnormal) # The calculated MAE by image_comparison is also over L-space which is identical in our case, thus image_comparison.mae returns 2/3 of the true MAE
            delta_e76 = image_comparison.delta_E76(f_lab_unnormal,target_lab_unnormal, batch_info=True)

       
        # Sample-weighted accumulation.
        total_g_loss += g_loss.detach().item() * batch_size
        total_d_loss += d_loss.detach().item() * batch_size
        total_rec_loss += (rec_loss.detach().item() * batch_size)

        total_mae += mae.detach().item() * batch_size 
        total_delta_e76 += delta_e76.detach().item() * batch_size
        
        total_samples += batch_size

    if total_samples == 0:
        raise RuntimeError("Train_one_epoch received an empty DataLoader.")

    # Returns Epoch averages
    return {
        "generator_loss": total_g_loss/total_samples,
        "discriminator_loss": total_d_loss/total_samples,
        "rec_loss": total_rec_loss/total_samples,
        "mae": total_mae/total_samples,
        "delta_e76": total_delta_e76/total_samples,
        }



def save_image(target_imgs: t.Tensor, pred_imgs: t.Tensor, curr_epoch: int, num_save:int = 5):
    """
    Saves the first 5 validation images as an epoch-wise comparison.

    target_imgs: RGB target images from the first validation batch. Shape: [B, 3, H, W], values in [0, 1].
    pred_imgs:t.Tensor, RGB generated images from the first validation batch. Shape: [B, 3, H, W], values in [0, 1].
    curr_epoch:int, Current training epoch.
    num_save:int, Number of Val-Images to save.
   """

    if target_imgs.shape != pred_imgs.shape:
        raise ValueError(f"target_imgs and pred_imgs must have the same shape, instead got {target_imgs.shape} and {pred_imgs.shape}.")
    
    if target_imgs.ndim != 4:
        raise ValueError("target_imgs and pred_imgs must have shape [B, 3, H, W].")


    if target_imgs.shape[1] != 3:
        raise ValueError(f"Expected RGB images with 3 channels, instead got {target_imgs.shape[1]}.")

    if target_imgs.shape[0] < num_save:
        raise ValueError(f"Expected at least {num_save} images in the validation batch, got {target_imgs.shape[0]}.")

    # Only use the first 'num_save' images from the first validation batch.
    target_imgs = target_imgs[:num_save].detach().cpu().clamp(0.0, 1.0)
    pred_imgs = pred_imgs[:num_save].detach().cpu().clamp(0.0, 1.0)

    os.makedirs("val_imgs", exist_ok=True)

    fig, axes = plt.subplots(nrows=num_save, ncols=2,figsize=(15, 20))

    axes[0, 0].set_title("Original Image", fontsize=18)
    axes[0, 1].set_title("Generated Image", fontsize=18)

    fig.suptitle(f"Epoch - {curr_epoch}", fontsize=25, fontweight="bold")

    for i in range(num_save):
        target_img = target_imgs[i].permute(1, 2, 0).numpy()
        pred_img = pred_imgs[i].permute(1, 2, 0).numpy()

        axes[i, 0].imshow(target_img)
        axes[i, 0].axis("off")

        axes[i, 1].imshow(pred_img)
        axes[i, 1].axis("off")

    fig.tight_layout()

    fig.savefig(f"val_imgs/epoch_{curr_epoch:03d}.png", dpi=200, bbox_inches="tight")
    print("\nSaved Image.\n")
    plt.close(fig)

@t.inference_mode()
def validate(generator: Generator, dataloader: DataLoader, device: t.device | str, curr_epoch: int, dtype: Optional[t.dtype] = None) -> dict[str, float]:

    generator.eval()
   
    image_comparison = ImageComparison()
   
    total_lab_mae = 0.0
    total_delta_e76 = 0.0
    total_delta_e00 = 0.0

    total_rgb_mae = 0.0
    total_rgb_psnr = 0.0
    total_rgb_ssim = 0.0

    total_samples = 0

    visualize_target = None
    visualize_pred = None

    for batch in dataloader:
        lab_img = image_builder(batch["rgb"], device=device)
        L_gray = lab_img["L_gray"]
        ab_gray = lab_img["ab_gray"]

        ab_rgb = lab_img["ab_rgb"]

        batch_size = L_gray.shape[0]

        # Building Generator input: [L_gray, ab_gray] -> Generator -> [L_gray, ab_pred]
        input_lab = t.cat([L_gray.unsqueeze(1), ab_gray], dim=1)

        target_lab = t.cat([L_gray.unsqueeze(1), ab_rgb], dim=1)

        # Inference
        with t.autocast(device_type=device, dtype=dtype):
            pred_lab = generator(input_lab)

        # ====== Lab-space evaluation ===== 
        pred_lab = pred_lab.float() # Converting back to FP32 for Accurate Colorspace conversions and calculating metrics.

        # Convert normalized Lab -> actual CIELAB values, ie. Un-normalized values
        pred_lab_unnormal = denormalize_lab(pred_lab)
        target_lab_unnormal = denormalize_lab(target_lab)

        lab_mae = (3/2) * image_comparison.mae(pred_lab_unnormal,target_lab_unnormal) # Same reason as in train_one_epoch.

        delta_e76 = image_comparison.delta_E76(pred_lab_unnormal,target_lab_unnormal, batch_info=True)
        delta_e00 = image_comparison.delta_E00(pred_lab_unnormal, target_lab_unnormal, batch_info=True)

        # RGB-space evaluation
        pred_rgb = LAB_2_RGB(pred_lab_unnormal, clip=True)
        target_rgb = LAB_2_RGB(target_lab_unnormal, clip=True)

        # Visualizing the Image
        if visualize_target is None:
            visualize_target = target_rgb.detach()
            visualize_pred = pred_rgb.detach()
            save_image(visualize_target, visualize_pred, curr_epoch, 5)

        rgb_mae = image_comparison.mae(pred_rgb,target_rgb)

        rgb_psnr = image_comparison.psnr(pred_rgb, target_rgb, max_i=1)

        rgb_ssim = image_comparison.ssim(pred_rgb, target_rgb, batch_info=True)

        total_lab_mae += lab_mae.item() * batch_size
        total_delta_e76 += delta_e76.item() * batch_size
        total_delta_e00 += delta_e00.item() * batch_size

        total_rgb_mae += rgb_mae.item() * batch_size
        total_rgb_psnr += rgb_psnr.item() * batch_size
        total_rgb_ssim += rgb_ssim.item() * batch_size

        total_samples += batch_size

    if total_samples == 0:
        raise ValueError("Validation dataloader produced no samples.")
    
    visualize_target = None
    return {
        # Lab-space metrics
        "val_lab_mae": total_lab_mae/total_samples,
        "val_delta_e76": total_delta_e76/total_samples,
        "val_delta_e00": total_delta_e00/total_samples,

        # RGB-space metrics
        "val_rgb_mae": total_rgb_mae/total_samples,
        "val_rgb_psnr": total_rgb_psnr/total_samples,
        "val_rgb_ssim": total_rgb_ssim/total_samples,
        }


from dataclasses import dataclass

@dataclass
class TrainConfig:
    # Training
    epochs:int = 1
    batch_size:int = 128
    val_every:int = 10
    save_every:int = 20
    seed:int = 42
    split_ratio:tuple[float, float, float] = (0.9, 0.05, 0.15)

    # Optimizer
    lr:float = 2e-4 # As per DCGAN Paper
    beta1:float = 0.5 # As per DCGAN paper
    beta2:float = 0.999
    eps:float = 1e-10
    use_fused:bool = False

    # Reconstruction loss
    lamda:float = 100.0
    use_l1:bool = True # True ==> Using L1 Loss AND False ==> Using Huber Loss
    delta:Optional[float] = None 
    
    # DataLoader
    n_workers:int = 0 # Number of Workers
    pin_memory:bool = False 
    prefetch_factor:int = 2 # No. of batches the dataloader should prefetch while processing the current batch.

    # Runtime
    device:Optional[str] = None
    compile_model:bool = False

    # Mixed Precision
    use_bf16: bool = True
    max_grad_norm: float = 1.0


def get_dtype(device: t.device | str, use_bf16: bool = True) -> Optional[t.dtype]:

    if not use_bf16:
        return None

    if device == "cuda" and t.cuda.is_bf16_supported():
        return t.bfloat16

    # FP32 fallback
    return None


def fit(config:TrainConfig = TrainConfig()):

    # Device Agnostic Code
    if config.device is None:
        device = "cuda" if t.cuda.is_available() else "cpu"
    else:
        device = config.device

    dtype = get_dtype(device, config.use_bf16)

    if dtype is not None:
        print(f"Mixed Precision: {dtype}")
    else:
        dtype = t.float32
        print("Mixed Precision: FP32")

    # Dataset
    train_dataset, validation_dataset, _ = split_dataset(root="dataset", seed=config.seed, split_ratio=config.split_ratio)

    collator = Custom_Collator()
    
    train_dataloader = DataLoader(dataset=train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.n_workers, pin_memory=config.pin_memory, collate_fn=collator, prefetch_factor=config.prefetch_factor)
    val_dataloader = DataLoader(dataset=validation_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.n_workers, pin_memory=config.pin_memory, collate_fn=collator, prefetch_factor=config.prefetch_factor)

    # Models
    generator = Generator().to(device)
    discriminator = Discriminator().to(device)

    # Same weight initialization as DCGAN paper.
    weight_initializer(generator, discriminator)

    # Optional torch.compile() to speed up training/inference
    if config.compile_model:
        try:
            generator = t.compile(generator)
            discriminator = t.compile(discriminator)
            print("torch.compile() enabled.")

        except Exception as error:
            print("torch.compile() failed. Continuing with uncompiled models.")
            print(f"Compilation error: {error}")

    # Optimizers
    optimizer_g = optim.Adam(generator.parameters(), lr=config.lr, betas=(config.beta1, config.beta2), eps=config.eps, fused= config.use_fused)

    optimizer_d = optim.Adam(discriminator.parameters(), lr=config.lr, betas=(config.beta1, config.beta2), eps=config.eps, fused= config.use_fused)

    # Loss
    loss_func = LossFunc(use_l1=config.use_l1, lamda=config.lamda, delta=config.delta).to(device)

    lamda_eff = config.lamda if config.use_l1 else config.lamda/config.delta # Just see the Effective Reconstruction Loss in Training Loops. ie. effective_reconstruction_loss = lamda_eff * reconstruction_loss
    # Dividing by delta directly here, because LossFunc will raise error if delta = None.

    val_metrics = {} # Just a initialization.

    # Training/Validating Metric History
    metric_hist = {
        "generator_loss": [],
        "discriminator_loss": [],
        "rec_loss": [],

        "train_mae": [],
        "train_delta_e76": [],
        
        "val_lab_mae": [],
        "val_delta_e76": [],
        "val_delta_e00": [],

        "val_rgb_mae": [],
        "val_rgb_psnr": [],
        "val_rgb_ssim": [],
        }
    
    start_epoch = 0

    checkpoint_path = os.path.join("logs", "checkpoint.pth")

    if os.path.isfile(checkpoint_path):

        print(f"Checkpoint found: {checkpoint_path}")
        print("Resuming training...")

        metric_hist, start_epoch = load_checkpoint(generator=generator, discriminator=discriminator, optimizer_g=optimizer_g, optimizer_d=optimizer_d, save_dir="logs", device=device)

        print(f"Resuming from epoch {start_epoch}")

    else:

        print("No checkpoint found.")
        print("Starting training from scratch.")
    
    for epoch in range(start_epoch, config.epochs):
        
        # Train
        train_metrics = train_one_epoch(generator=generator, discriminator=discriminator, dataloader=train_dataloader, optimizer_g=optimizer_g, optimizer_d=optimizer_d, loss_func=loss_func, 
                                        device=device, dtype=dtype, max_grad_norm=config.max_grad_norm)
        
        # Val
        if epoch%config.val_every == 0:
            val_metrics = validate(generator=generator, dataloader=val_dataloader, device=device, curr_epoch=epoch, dtype=dtype)
            metric_hist["val_lab_mae"].append(val_metrics["val_lab_mae"])
            metric_hist["val_delta_e76"].append(val_metrics["val_delta_e76"])
            metric_hist["val_delta_e00"].append(val_metrics["val_delta_e00"])

            metric_hist["val_rgb_mae"].append(val_metrics["val_rgb_mae"])
            metric_hist["val_rgb_psnr"].append(val_metrics["val_rgb_psnr"])
            metric_hist["val_rgb_ssim"].append(val_metrics["val_rgb_ssim"])


        # Updating Metrics/Loss History
        metric_hist["generator_loss"].append(train_metrics["generator_loss"])
        metric_hist["discriminator_loss"].append(train_metrics["discriminator_loss"])
        metric_hist["rec_loss"].append(train_metrics["rec_loss"])

        metric_hist["train_mae"].append(train_metrics["mae"])
        metric_hist["train_delta_e76"].append(train_metrics["delta_e76"])

        # Epoch information 
        print(f"\nEpoch-{epoch}")

        print(
            f"Train | "
            f"G: {train_metrics['generator_loss']:.6f} | "
            f"D: {train_metrics['discriminator_loss']:.6f} | "
            f"Recon: {lamda_eff*train_metrics['rec_loss']:.6f} | "
            f"MAE: {train_metrics['mae']:.6f} | "
            f"E76: {train_metrics['delta_e76']:.6f} | "
            )
        
        if epoch%config.val_every == 0:
            print(
                f"Val   | "
                f"Lab MAE: {val_metrics['val_lab_mae']:.6f} | "
                f"E76: {val_metrics['val_delta_e76']:.6f} | "
                 f"E00: {val_metrics['val_delta_e00']:.6f} | "
                 )

            print(
                f"RGB   | "
                f"MAE: {val_metrics['val_rgb_mae']:.6f} | "
                f"PSNR: {val_metrics['val_rgb_psnr']:.6f} | "
                f"SSIM: {val_metrics['val_rgb_ssim']:.6f}"
                )

        if epoch%config.save_every == 0 and epoch != 0:
            save_checkpoint(generator=generator, discriminator=discriminator, optimizer_g=optimizer_g, optimizer_d=optimizer_d, metric_history=metric_hist, next_epoch=epoch+1, save_dir="logs")
            print("\nSaved Model Succesfully")

    save_checkpoint(generator, discriminator, optimizer_g, optimizer_d, metric_hist, next_epoch=config.epochs+1, save_dir="logs")

def load_checkpoint(generator: Generator, discriminator: Discriminator, optimizer_g: Optimizer, optimizer_d: Optimizer, save_dir: str = "logs", device: t.device | str = "cpu") -> tuple[dict[str, list[float]], int]:

    checkpoint_path = os.path.join(save_dir, "checkpoint.pth")

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"No checkpoint found at: {checkpoint_path}")

    checkpoint = t.load(checkpoint_path, map_location=device)

    generator.load_state_dict(checkpoint["generator"])
    discriminator.load_state_dict(checkpoint["discriminator"])

    optimizer_g.load_state_dict(checkpoint["optimizer_g"])
    optimizer_d.load_state_dict(checkpoint["optimizer_d"])

    metric_history = checkpoint["history"]
    start_epoch = checkpoint["epoch"]

    return metric_history, start_epoch

def save_checkpoint(generator: Generator, discriminator: Discriminator, optimizer_g: Optimizer, optimizer_d: Optimizer, metric_history: dict[str, list[float]], next_epoch: int, save_dir: str = "logs") -> None:

    os.makedirs(save_dir, exist_ok=True)

    checkpoint = {
        # Next epoch to train
        "epoch": next_epoch,

        # Model states
        "generator": generator.state_dict(),
        "discriminator": discriminator.state_dict(),

        # Optimizer states
        "optimizer_g": optimizer_g.state_dict(),
        "optimizer_d": optimizer_d.state_dict(),

        # Training history
        "history": metric_history,
    }

    save_path = os.path.join(save_dir, "checkpoint.pth")

    t.save(checkpoint, save_path)



if __name__ == "__main__":

    config = TrainConfig(
        epochs = 200,
        batch_size = 128, # Same as DCGAN
        lr = 2e-4, # Same as DCGAN
        
        val_every = 10,
        save_every = 10,
       
        seed = 8758,
        split_ratio = (0.8, 0.05, 0.15),
        
        
        beta1 = 0.5, # Same as DCGAN
        beta2 = 0.999,
        eps = 1e-10,
        use_fused = True,

        lamda = 10.0, # 10x less than Pix2Pix's lambda
        use_l1 = True,
        delta = None, # Consider delta values = (1, 2, 4)/128, Why divide by 128? Because Suppose delta = 2, but thats in Lab units but images are normalized, thus we also normalization delta and divide by 128.

        n_workers = 16,
        pin_memory = True, 
        prefetch_factor=3,

        device = "cuda",
        compile_model = True,
        use_bf16 = True,
        max_grad_norm = 1.0
    )

    fit(config)
    
    print("=="*100)
    print(f"\n\nSuccesfully Trained the model for {config.epochs} epochs!!\n\n") 
