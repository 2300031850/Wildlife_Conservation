import os
import random
import struct

def write_ppm(filename, width, height, pixels):
    """Writes a P6 PPM format image file (supported by PIL/PyTorch/OpenCV)."""
    with open(filename, "wb") as f:
        f.write(f"P6\n{width} {height}\n255\n".encode('ascii'))
        f.write(bytes(pixels))

def create_synthetic_bmp(filename, width, height, draw_func):
    """Generates 24-bit uncompressed BMP image natively without external libraries."""
    row_padding = (4 - (width * 3) % 4) % 4
    filesize = 54 + (width * 3 + row_padding) * height

    # BMP Header
    bmp = bytearray()
    bmp += b'BM'
    bmp += struct.pack('<I', filesize)
    bmp += b'\x00\x00\x00\x00' # Reserved
    bmp += struct.pack('<I', 54) # Pixel data offset

    # DIB Header
    bmp += struct.pack('<I', 40) # Header size
    bmp += struct.pack('<i', width)
    bmp += struct.pack('<i', height) # Bottom-up
    bmp += struct.pack('<H', 1)  # Color planes
    bmp += struct.pack('<H', 24) # Bits per pixel
    bmp += struct.pack('<I', 0)  # Compression (none)
    bmp += struct.pack('<I', (width * 3 + row_padding) * height)
    bmp += struct.pack('<i', 2835) # Horizontal res
    bmp += struct.pack('<i', 2835) # Vertical res
    bmp += b'\x00\x00\x00\x00' * 2

    # Pixel data
    pixel_bytes = bytearray()
    for y in range(height):
        # BMP is bottom-to-top
        py = height - 1 - y
        row = bytearray()
        for x in range(width):
            r, g, b = draw_func(x, py, width, height)
            row += bytes([b, g, r]) # BGR
        row += b'\x00' * row_padding
        pixel_bytes += row

    bmp += pixel_bytes
    with open(filename, 'wb') as f:
        f.write(bmp)

def generate_samples(output_dir="./sample_images"):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Empty Frame (Windy foliage background)
    def draw_empty(x, y, w, h):
        r = 30 + (y * 20) // h + random.randint(-5, 5)
        g = 70 + (y * 30) // h + random.randint(-10, 10)
        b = 25 + (y * 15) // h + random.randint(-5, 5)
        return max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))

    # 2. Low-Light IR Leopard Frame
    def draw_ir_leopard(x, y, w, h):
        # Low light IR background (low brightness)
        val = 25 + random.randint(-3, 3)
        # Leopard body oval
        dx, dy = (x - 320) / 120.0, (y - 250) / 70.0
        if dx*dx + dy*dy <= 1.0:
            val = 140 + random.randint(-15, 15)
            # Spot simulation
            if ((x // 15) % 2 == 0) and ((y // 15) % 2 == 0):
                val = 40
        # Head
        hdx, hdy = (x - 420) / 45.0, (y - 220) / 45.0
        if hdx*hdx + hdy*hdy <= 1.0:
            val = 150
            if (x - 435)**2 + (y - 215)**2 <= 25: # Eye reflection
                return 240, 240, 210
        return val, val, val

    # 3. Asian Elephant Daylight Frame
    def draw_elephant(x, y, w, h):
        if y < 180: # Sky
            return 180, 200, 230
        # Elephant body
        edx, edy = (x - 300) / 140.0, (y - 290) / 100.0
        if edx*edx + edy*edy <= 1.0:
            return 80, 85, 90
        # Trunk
        if 130 <= x <= 160 and 260 <= y <= 350:
            return 75, 80, 85
        # Ground
        return 40, 100, 50

    # 4. Deer in Forest
    def draw_deer(x, y, w, h):
        # Deer body
        ddx, ddy = (x - 380) / 70.0, (y - 270) / 45.0
        if ddx*ddx + ddy*ddy <= 1.0:
            return 160, 90, 40
        # Foliage occlusion lines
        if (x * 7 + y * 3) % 43 < 6:
            return 20, 120, 30
        return 35, 75, 40

    create_synthetic_bmp(os.path.join(output_dir, "CAM001_20260807_010215_empty_windy.bmp"), 320, 240, draw_empty)
    create_synthetic_bmp(os.path.join(output_dir, "CAM002_20260807_031540_leopard_ir_night.bmp"), 320, 240, draw_ir_leopard)
    create_synthetic_bmp(os.path.join(output_dir, "CAM001_20260807_142209_elephant_daylight.bmp"), 320, 240, draw_elephant)
    create_synthetic_bmp(os.path.join(output_dir, "CAM003_20260807_174512_deer_occluded.bmp"), 320, 240, draw_deer)

    print(f"[Samples Created] Native 24-bit BMP camera trap images created in {output_dir}")

if __name__ == "__main__":
    generate_samples()
