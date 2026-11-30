"""Generate synthetic photo sets for vision spike evaluation."""
import os
import cv2
import numpy as np


def create_base_angle_image(angle: str, seed: int = 42) -> np.ndarray:
    """Create a rich, textured image representing a vehicle angle with detectable keypoints."""
    np.random.seed(seed)
    # 640x480 canvas
    img = np.full((480, 640, 3), 220, dtype=np.uint8)

    # Background texture
    for _ in range(50):
        pt1 = (np.random.randint(0, 640), np.random.randint(0, 480))
        pt2 = (np.random.randint(0, 640), np.random.randint(0, 480))
        color = (int(np.random.randint(180, 240)), int(np.random.randint(180, 240)), int(np.random.randint(180, 240)))
        cv2.line(img, pt1, pt2, color, 1)

    # Scooter body silhouette & panels
    # Main body panel (blue scooter)
    cv2.rectangle(img, (140, 150), (500, 380), (160, 80, 40), -1)
    cv2.rectangle(img, (160, 170), (480, 360), (200, 110, 50), -1)

    # Headlight / taillight / side decals depending on angle
    if angle in ("front", "closeup"):
        # Big circular headlight with chrome rim
        cv2.circle(img, (320, 240), 65, (240, 240, 240), -1)
        cv2.circle(img, (320, 240), 65, (100, 100, 100), 5)
        # Handlebars
        cv2.line(img, (180, 180), (460, 180), (50, 50, 50), 12)
        # Number plate
        cv2.rectangle(img, (260, 320), (380, 360), (255, 255, 255), -1)
        cv2.putText(img, "GA 01 A 1234", (265, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
    elif angle == "back":
        # Red taillight & indicators
        cv2.rectangle(img, (280, 210), (360, 270), (0, 0, 220), -1)
        cv2.circle(img, (240, 240), 25, (0, 160, 255), -1)
        cv2.circle(img, (400, 240), 25, (0, 160, 255), -1)
        # Number plate
        cv2.rectangle(img, (260, 310), (380, 350), (255, 255, 255), -1)
        cv2.putText(img, "GA 01 A 1234", (265, 335), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)
    elif angle == "left":
        # Left side panel details
        cv2.ellipse(img, (320, 260), (160, 90), 0, 0, 360, (180, 95, 45), -1)
        cv2.putText(img, "RentSaathi", (240, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        # Wheels
        cv2.circle(img, (200, 380), 50, (30, 30, 30), -1)
        cv2.circle(img, (440, 380), 50, (30, 30, 30), -1)
    elif angle == "right":
        # Right side panel & exhaust pipe
        cv2.ellipse(img, (320, 260), (160, 90), 0, 0, 360, (180, 95, 45), -1)
        cv2.putText(img, "Activa 6G", (250, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.line(img, (220, 370), (450, 350), (80, 80, 80), 16)

    # Add corner and edge textures for robust ORB feature matching
    for i in range(150, 490, 30):
        for j in range(160, 370, 30):
            cv2.circle(img, (i, j), 3, (120, 50, 20), -1)

    return img


def apply_camera_transform(img: np.ndarray, angle_deg: float = 1.0, tx: float = 4.0, ty: float = 3.0) -> np.ndarray:
    """Simulate realistic slight handheld camera shift between pickup and return."""
    h, w = img.shape[:2]
    center = (w / 2, h / 2)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    M[0, 2] += tx
    M[1, 2] += ty
    transformed = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return transformed


def add_lighting_changes(img: np.ndarray) -> np.ndarray:
    """Simulate changes in ambient lighting and shadows without physical damage."""
    h, w = img.shape[:2]
    # Brightness increase + gentle gradient shadow across the image
    float_img = img.astype(np.float32) * 1.15
    y_grad = np.linspace(0.85, 1.1, h).reshape(h, 1, 1)
    x_grad = np.linspace(0.9, 1.15, w).reshape(1, w, 1)
    float_img = float_img * y_grad * x_grad
    clipped = np.clip(float_img, 0, 255).astype(np.uint8)
    return clipped


def add_physical_damage(img: np.ndarray, angle: str) -> np.ndarray:
    """Add noticeable scratches and dent damage to the vehicle panel."""
    damaged = img.copy()
    if angle in ("left", "right"):
        # Big deep scratch on side body panel
        cv2.line(damaged, (270, 230), (390, 250), (20, 20, 20), 5)
        cv2.line(damaged, (270, 235), (385, 253), (250, 250, 250), 2)
        # Dent circle
        cv2.circle(damaged, (330, 280), 22, (70, 30, 10), -1)
    elif angle == "front":
        # Cracked headlight lens or broken indicator
        cv2.line(damaged, (300, 210), (345, 270), (30, 30, 30), 4)
        cv2.line(damaged, (345, 270), (360, 230), (30, 30, 30), 4)
    elif angle == "back":
        # Smashed taillight section
        cv2.rectangle(damaged, (290, 220), (340, 260), (30, 30, 30), -1)
    else:  # closeup
        # Scratched paint
        for offset in range(-8, 9, 4):
            cv2.line(damaged, (280, 210 + offset), (370, 260 + offset), (25, 25, 25), 3)

    return damaged


def generate_all_samples(base_dir: str = "samples"):
    angles = ["front", "back", "left", "right", "closeup"]
    sets = ["clean", "lighting", "marked"]

    for set_name in sets:
        before_dir = os.path.join(base_dir, set_name, "before")
        after_dir = os.path.join(base_dir, set_name, "after")
        os.makedirs(before_dir, exist_ok=True)
        os.makedirs(after_dir, exist_ok=True)

        for i, angle in enumerate(angles):
            base_img = create_base_angle_image(angle, seed=100 + i)
            # Before photo
            before_path = os.path.join(before_dir, f"{angle}.jpg")
            cv2.imwrite(before_path, base_img)

            # After photo
            if set_name == "clean":
                after_img = apply_camera_transform(base_img, angle_deg=0.5, tx=2.0, ty=1.0)
            elif set_name == "lighting":
                shifted = apply_camera_transform(base_img, angle_deg=-0.6, tx=-2.0, ty=3.0)
                after_img = add_lighting_changes(shifted)
            elif set_name == "marked":
                shifted = apply_camera_transform(base_img, angle_deg=0.7, tx=3.0, ty=-2.0)
                after_img = add_physical_damage(shifted, angle)
            else:
                after_img = base_img.copy()

            after_path = os.path.join(after_dir, f"{angle}.jpg")
            cv2.imwrite(after_path, after_img)

    print(f"Generated sample datasets in {base_dir}")


if __name__ == "__main__":
    generate_all_samples()
