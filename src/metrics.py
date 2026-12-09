import torch as t
from torch import nn
import torch.nn.functional as F

class ImageComparison():
    def __init__(self) -> None:
        pass
    
    def mae(self, img1: t.Tensor , img2: t.Tensor) -> t.Tensor:
        '''
        Explicit function for Mean Absolute Error.
        For p=1, this is same as p_error function but is faster than p_error due to its simple implementation.
        '''
        return abs(img1-img2).mean()


    def p_error(self, img1: t.Tensor, img2: t.Tensor, p:int = 1) -> t.Tensor:
        '''
        For a positive integer p, the p_error is given by the formula:
            ((|g-a|**p)/n)**(1/p)

        For p = 1 => Mean Absolute Error (Default)
        For p = 2 => Root Mean Square Error
        '''
        
        if not isinstance(p, int):
            raise TypeError("p should be an integer")
        if p<=0:
            raise ValueError("p should be a positive integer")
        
        return ((abs(img1-img2)**p).mean())**(1/p)
    
    def mse(self, img1: t.Tensor, img2: t.Tensor) -> t.Tensor:
        '''
        Explicit function for Mean Squared Error.
        The Above p_error function does not have MSE contained in it for any value of p.
        '''
        return ((img1-img2)**2).mean()

    def psnr(self, img1: t.Tensor, img2: t.Tensor, max_i:int = 255) -> t.Tensor:
        '''
        PSNR: Peak Signal-to-Noise Ratio
        Higher is Better.
        Better information when used in RGH spaces
        
        max_i:int = 128, This is the maximum pixel-value in a image.
        For RGB or Grayscale it is 255
        For L channel in Lab is 100. 
        For ab channels in Lab is 128.

        This metric is less useful for Lab color space due to different max_i.
        '''
        denom = self.mse(img1, img2)
        return 10*t.log10(max_i**2 / denom)


    def ssim(self, img1: t.Tensor, img2: t.Tensor, batch_info:bool = False) -> t.Tensor:
        """
        Computes Structural Similarity Index (SSIM) between two RGB image batches.
        
        batch_info:bool, If True then return the mean across the batch_dimension.
        img1: Tensor of shape [B, 3, H, W], values in [0, 1].
        img2: Tensor of shape [B, 3, H, W], values in [0, 1].

        The color of the 2 images may look almost perfect and other metrics like MAE/PSNR may also look good but the Output image is structurally degraded. Thus, SSIM can expose this flaw.
        
        Particularly it can be useful when the generated image have:
            blurness
            texture loss
            edge artifacts
            local structural distortions
            checkerboard artifacts
        """


        if img1.shape != img2.shape:
            raise ValueError(f"img1 and img2 must have identical shapes, but instead got {img1.shape} and {img2.shape}.")
        
        if img1.ndim != 4:
            raise ValueError("img1 and img2 must have shape [B, 3, H, W].")


        if img1.shape[1] != 3:
            raise ValueError(f"SSIM expects RGB images with C=3, but instead got C={img1.shape[1]}.")

        if img1.shape[-2] < 11 or img1.shape[-1] < 11:
            raise ValueError("H and W must both be at least 11 for the default SSIM window.")

        if not (t.is_floating_point(img1) and t.is_floating_point(img2)):
            raise TypeError("img1 and img2 must be floating-point tensors.")

        if img1.device != img2.device:
            raise ValueError("img1 and img2 must be on the same device.")

        # SSIM constants for images whose dynamic range is [0, 1].
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        # Gaussian window.
        kernel_size = 11
        sigma = 1.5

        coords = t.arange(kernel_size, device=img1.device, dtype=img1.dtype)

        coords = coords - (kernel_size - 1)/2

        gaussian = t.exp(-(coords**2) / (2 * sigma ** 2))
        gaussian = gaussian/gaussian.sum()

        window_2d = gaussian[:, None] @ gaussian[None, :]

        # One independent Gaussian window per RGB channel.
        window = window_2d.expand(img1.shape[1], 1, kernel_size, kernel_size)

        padding = kernel_size//2

        # Reflect padding avoids introducing artificial zero-valued borders.
        img1 = F.pad(img1, (padding, padding, padding, padding), mode="reflect")
        img2 = F.pad(img2, (padding, padding, padding, padding), mode="reflect")

        # Local means.
        mu1 = F.conv2d(img1, window, groups=3)
        mu2 = F.conv2d(img2, window, groups=3)

        # Local variances and covariance.
        mu1_sq = mu1**2
        mu2_sq = mu2**2
        mu1_mu2 = mu1*mu2

        sigma1_sq = F.conv2d(img1 ** 2, window, groups=3) - mu1_sq
        sigma2_sq = F.conv2d(img2 ** 2, window, groups=3) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, groups=3) - mu1_mu2

        # SSIM map.
        numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

        ssim_map = numerator/denominator
        
        if batch_info:
            return ssim_map.mean()

        # Average spatially, then average the three RGB channels.
        return ssim_map.mean(dim=(1, 2, 3))        
 

    def delta_E76(self, img1: t.Tensor, img2: t.Tensor, batch_info:bool = False) -> t.Tensor:
        '''
        batch_info:bool, If True then return the mean across the batch_dimension.
        
        Only to be used for images in Lab color space.
        This acts as the Euclidean distance in the Lab space.

        Particularly this answers the question: How far apart are the predicted and ground-truth colors in Lab color space.
        '''
        if img1.shape != img2.shape:
            raise ValueError(f"Image-1 and Image-2 must be of the same shape but instead got shapes as {img1.shape} AND {img2.shape}.")

        if img1.ndim != 4: 
            raise ValueError(f"Both the Images must have a size of the form [B, C, H, W], but instead got: {img1.shape}.")
    
        if img1.shape[1] != 3:
            raise ValueError(f"The images should have 3 color channels, but instead got number of color chanels: {img1.shape[1]}")

        diff_L = (img1[:, 0, :, :] - img2[:, 0, :, :])**2
        diff_a = (img1[:, 1, :, :] - img2[:, 1, :, :])**2
        diff_b = (img1[:, 2, :, :] - img2[:, 2, :, :])**2

        result = t.sqrt(diff_L + diff_a + diff_b)
        
        if batch_info:
            return result.mean() 

        return result


    def delta_E00(self, img1: t.Tensor, img2: t.Tensor, batch_info:bool = False) -> t.Tensor:
        """
        batch_info:bool, If True then return the mean across the batch_dimension.

        Computes the CIEDE2000/detlaE00 color difference map between two tensors.
        ONLY for Lab Color Space.

        CIEDE2000-deltaE500 Metric.
        Most important metric of all.
       
        It incoporates corrections involving:
            lightness
            chroma
            hue
            interactions between chroma and hue
            perceptual non-uniformities
        """
        
        if img1.shape != img2.shape:
            raise ValueError(f"Image-1 and Image-2 must be of the same shape but instead got shapes as {img1.shape} AND {img2.shape}.")

        if img1.ndim != 4: 
            raise ValueError(f"Both the Images must have a size of the form [B, C, H, W], but instead got: {img1.shape}.")

        if img1.shape[1] != 3:
            raise ValueError(f"The images should have 3 color channels, but instead got number of color chanels: {img1.shape[1]}")

        # Constants required for the CIEDE2000 formula
        rad2deg = 180/t.pi
        deg2rad = t.pi/180

        L1, a1, b1 = img1[:, 0], img1[:, 1], img1[:, 2]
        L2, a2, b2 = img2[:, 0], img2[:, 1], img2[:, 2]

        # Calculates Chroma C         
        C1 = t.sqrt(a1**2 + b1**2)
        C2 = t.sqrt(a2**2 + b2**2)
        C = (C1 + C2) / 2

        C7 = C**7
        
        # Structural Compensation scaling factor G
        G = 0.5 * (1 - t.sqrt(C7 / (C7 + 25**7)))

        # Transforms the axes to isolate and correct neutral grays
        a1_prime = a1 * (1 + G)
        a2_prime = a2 * (1 + G)

        C1_prime = t.sqrt(a1_prime**2 + b1**2)
        C2_prime = t.sqrt(a2_prime**2 + b2**2)
        C_bar = (C1_prime + C2_prime)/2

        # Computes Hue Angles
        # Output maps are converted from radians to a clean 0 to 360 degree color wheel
        h1_prime = t.atan2(b1, a1_prime) * rad2deg
        h1_prime = t.where(h1_prime < 0, h1_prime + 360, h1_prime)
        
        h2_prime = t.atan2(b2, a2_prime) * rad2deg
        h2_prime = t.where(h2_prime < 0, h2_prime + 360, h2_prime)

        # Computes coordinate differences
        delta_L_prime = L2 - L1
        delta_C_prime = C2_prime - C1_prime

        # Handles modular boundary constraints for wrapping hue differences (-180 to 180 degrees)
        h_diff = h2_prime - h1_prime
        h_sum = h1_prime + h2_prime
        
        delta_h_prime = t.where(C1 * C2 == 0, t.zeros_like(h_diff), h_diff)
        delta_h_prime = t.where((C1 * C2 != 0) & (t.abs(h_diff) <= 180.0), h_diff, delta_h_prime)
        delta_h_prime = t.where((C1 * C2 != 0) & (h_diff > 180.0), h_diff - 360.0, delta_h_prime)
        delta_h_prime = t.where((C1 * C2 != 0) & (h_diff < -180.0), h_diff + 360.0, delta_h_prime)

        delta_H_prime = 2*t.sqrt(C1_prime * C2_prime) * t.sin(delta_h_prime * deg2rad / 2.0)

        # Arithmetic Mean Hue (h_bar_prime) evaluation rules
        h_bar = t.where(C1 * C2 == 0, h_sum, h_sum/2)
        h_bar = t.where((C1 * C2 != 0) & (t.abs(h_diff) <= 180), h_sum/2, h_bar)
        h_bar = t.where((C1 * C2 != 0) & (t.abs(h_diff) > 180) & (h_sum < 360), (h_sum + 360)/2, h_bar)
        h_bar = t.where((C1 * C2 != 0) & (t.abs(h_diff) > 180) & (h_sum >= 360), (h_sum - 360)/2, h_bar)

        # Positional Weightings (T, S_L, S_C, S_H) based on human vision sensitivity
        T = 1 - 0.17*t.cos((h_bar - 30) * deg2rad) + 0.24*t.cos((2 * h_bar) * deg2rad) + 0.32*t.cos((3*h_bar + 6) * deg2rad) - 0.20 * t.cos((4 * h_bar - 63) * deg2rad)

        L_bar = (L1 + L2) / 2
        S_L = 1 + (0.015*(L_bar - 50)**2) / t.sqrt(20 + (L_bar - 50)**2)
        S_C = 1 + 0.045 * C_bar
        S_H = 1 + 0.015 * C_bar * T

        # Hue Rotation Term (R_T) to account for blue region variations near 275 degrees
        delta_theta = 30 * t.exp(-((h_bar - 275) / 25)**2)
        C_bar_prime7 = C_bar**7
        R_C = 2* t.sqrt(C_bar_prime7 / (C_bar_prime7 + 25**7))
        R_T = -t.sin(2 * delta_theta * deg2rad) * R_C

        # Finally combined formula evaluation (Default Parametric Factors Setting: k_L=1, k_C=1, k_H=1)
        term_L = delta_L_prime/S_L
        term_C = delta_C_prime/S_C
        term_H = delta_H_prime/S_H

        # To avoid negative numbers inside sqrt due to floating point precision errors, I clamped it.
        result = t.sqrt(t.clamp(term_L**2 + term_C**2 + term_H**2 + R_T * term_C * term_H, min=0.0))

        if batch_info:
            return result.mean()

        return result


# =================================================================================================================================

from typing import Optional
class LossFunc(nn.Module):
    '''
    Combined reconstruction + LSGAN loss for model.

    The adversarial component follows the 0-1 coding scheme from the LSGAN paper:
     Real image -> Discriminator target = 1
     Fake image -> Discriminator target = 0

    For the Generator, fake images are trained toward a Discriminator score of 1.

    The final Generator objective is:L_G = L_LSGAN + lamda * L_reconstruction
        where L_reconstruction is either L1 loss or Huber loss(delta) depending on `use_l1`.

    The original LSGAN paper uses the squared error formulation because it replaces the conventional GAN log-loss with a least-squares objective.
    According to the paper, the two generator objective formulations have similar practical performance, so the implementation uses the paper's 2nd formulation.
    '''

    def __init__(self, use_l1:bool = True, lamda:float = 100, delta: Optional[float] = None) -> None:
        super().__init__()

        self.use_l1 = use_l1
        self.lamda = lamda if use_l1 else lamda/delta # Adjusting Lamda for Huber Loss, ie. lamda_effective = lamda/delta
        self.delta = delta

        # Huber loss requires a valid positive delta. It is only relevant when L1 reconstruction is disabled.
        if not use_l1:
            if delta is None:
                raise ValueError("delta must be provided when use_l1=False.")

            if delta <= 0:
                raise ValueError("delta must be greater than 0.")

        if lamda < 0:
            raise ValueError("lamda must be greater than or equal to 0.")

    def _LSGAN_loss(self, discriminator_score: t.Tensor, target_score: t.Tensor) -> t.Tensor:
        """
        General Function for the Least-Squares Adversarial Loss.
        This directly follows the LSGAN formulation: 0.5 * E[(D(x) - target)**2]
        0-1 coding scheme:
            real target -> 1
            fake target -> 0
        """
        return 0.5 * t.mean((discriminator_score - target_score)**2)

    def generator_lsgan_loss(self, fake_score: t.Tensor) -> t.Tensor:
        """
        LSGAN objective for the Generator. The Generator wants the Discriminator to classify generated images as real.
        Therefore: D(G(x)) -> 1
        """
        real_target = t.ones_like(fake_score)
        return self._LSGAN_loss(discriminator_score=fake_score, target_score=real_target)

    def discriminator_lsgan_loss(self, real_score: t.Tensor, fake_score: t.Tensor) -> t.Tensor:
        """
        LSGAN objective for the Discriminator.
        The Discriminator is trained using the 0-1 coding scheme:
            Real images -> 1
            Fake images -> 0

        Therefore:
            L_D = 0.5 * (E[(D(real) - 1)**2] +  E[D(fake)**2])
        """

        real_target = t.ones_like(real_score)
        fake_target = t.zeros_like(fake_score)

        real_loss = self._LSGAN_loss(discriminator_score=real_score, target_score=real_target)
        fake_loss = self._LSGAN_loss(discriminator_score=fake_score, target_score=fake_target)

        return real_loss + fake_loss

    def reconstruction_loss(self, pred: t.Tensor, target: t.Tensor) -> t.Tensor:
        """
        Computes the reconstruction loss.
        When use_l1=True:
         L_reconstruction = L1

        When use_l1=False:
         L_reconstruction = Huber_{delta}

        The reconstruction term encourages the Generator to produce chromatic values (ab-chanels) that remain close to the ground truth.
        """
        
        # Removing the L-channel dependency because the Generator never predicts L.
        # L is derived from the grayscale input and is preserved by the Generator. Therefore, comparing L_gray against L_rgb would introduce an error term for a quantity the Generator never predicts.
        pred = pred[:, 1:, :, :]
        target = target[:, 1:, :, :]

        if self.use_l1:
            return F.l1_loss(pred, target)

        return F.huber_loss(input=pred, target=target, reduction="mean", delta=self.delta)

    def forward(self, fake_score: t.Tensor, pred: t.Tensor, target: t.Tensor) -> t.Tensor:
        """
        Computes the complete Generator objective.

        The Generator minimizes: L_G =L_LSGAN(G) + lambda * L_reconstruction

        With the 0-1 coding scheme, the Generator attempts to make D(G(x)) -> 1 while the reconstruction term forces the generated color information toward the ground-truth color information.
        """

        lsgan_loss = self.generator_lsgan_loss(fake_score)

        reconstruction_loss = self.reconstruction_loss(pred,target)

        return lsgan_loss + self.lamda * reconstruction_loss







if __name__ == "__main__":
    errors = ImageComparison()
    
    img = t.randint(low = 0, high=255, size=[2, 3, 32, 32]).float()
    pred_img = t.randint_like(input=img, low=0, high=255).float()

    print("MAE:", errors.p_error(img, pred_img, p=1))
    print("MSE:", errors.mse(img, pred_img))
    print("PSNR:", errors.psnr(img, pred_img))
    print("SSIM:", errors.ssim(img/255, pred_img/255, True))

    print("delta_E76:", errors.delta_E76(img, pred_img, batch_info=True))
    print("delta_E00:", errors.delta_E00(img, pred_img, batch_info=True))
    
