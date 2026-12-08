from __future__ import annotations
import torch as t


# All the below conversion values have been taken from Bruce Lindbloom Website

# sRGB -> XYZ
M = t.tensor(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=t.float
)

# XYZ -> sRGB
M_inv = t.tensor(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660,  1.8760108,  0.0415560],
        [0.0556434, -0.2040259,  1.0572252],
    ],
    dtype=t.float
)

# Constant to Convert RGB images to Linear RGB images.
gamma = 1.09 # Did not use 2.2 OR 2.4, please read report to understand the reason behind it.

# D65 reference white
D65 = t.tensor([0.95047, 1.00000, 1.08883], dtype=t.float)

# CIE Lab constants.
# These Constrants are used to convert XYZ to LAB and vice-versa.
EPS = 216/24389
KAPPA = 24389/27


# Utility Functions
def _check_valid_img(x: t.Tensor, name: str = "") -> None:
    if x.ndim != 4:
        raise ValueError(f"{name}: expected [B,C,H,W], got {x.shape}")

    if x.shape[1] != 3:
        raise ValueError(f"{name}: expected 3 channels, got {x.shape[1]}")

def _matrix_conv(M: t.Tensor, x: t.Tensor) -> t.Tensor:
    '''
    Given a matrix M, this function converts M's data type and device to match the datatype and device of x.
    This ensure that there NO datatype/device conflicts between M and x.
    '''
    return M.to(device=x.device, dtype=x.dtype)

# sRGB -> Linear RGB
def srgb_to_linear(img: t.Tensor) -> t.Tensor:
    """
    Converts sRGB to linear RGB.

    Input: [B,3,H,W]

    Output: Linear RGB image.
    """

    _check_valid_img(img)

    mask = img > 0.04045
    return t.where(mask, ((img + 0.055) / 1.055)**gamma, img/12.92)

# Linear RGB -> sRGB
def linear_to_srgb(img: t.Tensor) -> t.Tensor:
    """
    Converts linear RGB to sRGB.

    Input: [B,3,H,W]

    Output: Image in sRGB color space
    """

    _check_valid_img(img)
    mask = img > 0.0031308
    return t.where(mask, 1.055 * (t.clamp(img,0)**(1.0 / gamma)) - 0.055, 12.92 * img)


# RGB -> XYZ
def RGB_2_XYZ(img: t.Tensor) -> t.Tensor:
    """
    sRGB -> XYZ.

    Input: [B,3,H,W], in the sRGB space

    Output: Its the image in XYZ space
    """

    _check_valid_img(img)
 
    rgb_linear = srgb_to_linear(img)

    M_proper = _matrix_conv(M,img)

    xyz = t.einsum("ij,bjhw->bihw", M_proper, rgb_linear)

    return xyz

# XYZ -> RGB
def XYZ_2_RGB(img: t.Tensor, clip:bool = True) -> t.Tensor:
    """
    XYZ -> sRGB.
    Input: [B,3,H,W] should be in XYZ color space
    Clip:bool, Clips the image values in [0,1]
    Output: Image in RGB color space
    """

    _check_valid_img(img, "XYZ")


    matrix = _matrix_conv(M_inv, img)

    rgb_linear = t.einsum("ij,bjhw->bihw", matrix,img)

    rgb = linear_to_srgb(rgb_linear)

    if clip:
        rgb = rgb.clamp(0.0,1.0,)

    return rgb


# =================================================================================================================

# Helper Functions during conversion of XYZ to LAB and vice-versa
def _lab_f(x: t.Tensor) -> t.Tensor:
    mask = x > EPS
    return t.where(mask, x**(1/3), (KAPPA*x + 16)/116)


def _lab_f_inv(x: t.Tensor) -> t.Tensor:
    x_3 = x**3
    mask = x_3 > EPS
    return t.where(mask, x_3, (116*x - 16)/KAPPA).unsqueeze(1)

# XYZ -> Lab
def XYZ_2_LAB(img: t.Tensor) -> t.Tensor:
    """
    Input: [B, C, H, W] in the XYZ color space

    Taken D65 as reference white.

    Output: Image in Lab color space
    """

    _check_valid_img(img, "XYZ")

    ref_white = _matrix_conv(D65, img).view(1, 3, 1, 1)

    xyz_normalized = img/ref_white

    f = _lab_f(xyz_normalized)

    fx = f[:, 0, :, :].unsqueeze(1)
    fy = f[:, 1, :, :].unsqueeze(1)
    fz = f[:, 2, :, :].unsqueeze(1)


    L = 116*fy - 16
    a = 500*(fx - fy)
    b = 200*(fy - fz)

    return t.cat([L, a, b],dim=1)


# Lab -> XYZ
def LAB_2_XYZ(img: t.Tensor) -> t.Tensor:
    """
    Input: [B, C, H, W] in the Lab color space.
    
    Ouput: Image in XYZ space
    """

    _check_valid_img(img, "Lab")

    ref_white = _matrix_conv(D65, img).view(1, 3, 1, 1)

    L = img[:, 0, :, :]
    a = img[:, 1, :, :]
    b = img[:, 2, :, :]

    fy = (L + 16)/116
    fx = fy + a/500
    fz = fy - b/200

    xyz_normalized = t.cat(
        [
            _lab_f_inv(fx),
            _lab_f_inv(fy),
            _lab_f_inv(fz),
        ],
        dim=1,
    ) 

    return xyz_normalized * ref_white 
    


# RGB -> Lab
def RGB_2_LAB(img: t.Tensor) -> t.Tensor:
    return XYZ_2_LAB(RGB_2_XYZ(img))

# Lab -> RGB 
def LAB_2_RGB(img: t.Tensor, clip:bool = True) -> t.Tensor:
    return XYZ_2_RGB(LAB_2_XYZ(img), clip=clip)


# Grayscale conversion
def RGB_2_Grayscale(img: t.Tensor) -> t.Tensor:
    """
    Convert RGB to grayscale using the specified weights for sRGB space:
        gray = 0.2126*R + 0.7152*G + 0.0722*B
    Note: This formula is only for sRGB space and other RGB spaces may cause error.

    Input: [B,3,H,W] in sRGB space

    Output: [B,1,H,W] Grayscale version of the image.
    """

    _check_valid_img(img, "sRGB")

    W = t.tensor([0.2126, 0.7152, 0.0722], device=img.device, dtype=img.dtype)

    W = W.view(1, 3, 1, 1)

    return (img * W).sum(dim=1, keepdim=True)

    
# Normalize LAB channels of an image.
def normalize_lab(img: t.Tensor) -> t.Tensor:
    """
    L  : [0,100] -> [0,1]
    a,b: approximately [-128,127] -> approximately [-1,1]
    """

    _check_valid_img(img, "Lab")

    lab = img.clone()

    lab[..., 0, :, :] /= 100 # Luminance Channel (L)
    lab[..., 1:3, :, :] /= 128 # ab channels

    return lab


def denormalize_lab(img: t.Tensor) -> t.Tensor:
    """
    Converts normalized Lab values back to normal CIELab values.
    """

    _check_valid_img(img, "Lab")

    lab = img.clone()

    lab[..., 0, :, :] *= 100 # L channel
    lab[..., 1:3, :, :] *= 128 # ab channel

    return lab

def image_builder(img: t.Tensor, device:t.device | str = "cpu") -> dict[str, t.Tensor]:
    '''
    Builds the images/channels to which will be directly used in training.
    '''
    img = img.float().clamp(0.0, 1.0).to(device)
    gray = RGB_2_Grayscale(img)
    gray_rgb = gray.repeat(1, 3, 1, 1)

    lab_gray = normalize_lab(RGB_2_LAB(gray_rgb))
    lab_rgb = normalize_lab(RGB_2_LAB(img))

    
    return {
        "L_gray": lab_gray[:, 0, :, :],
        "ab_gray": lab_gray[:, 1:3, :, :],
        # "L_rgb": lab_rgb[:, 0, :, :], --> NOT Required
        "ab_rgb": lab_rgb[:, 1:3, :, :],
        }


if __name__ == "__main__":
    a = t.randn(1, 3, 96, 96)
    device = "cuda"
    a = a.to(device)

    _ = image_builder(a, device=device)
    print("Passed")

