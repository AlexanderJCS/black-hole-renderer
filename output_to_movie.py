import os
import sys
import argparse
import imageio.v2 as imageio

SUPPORTED_EXTENSIONS = (".png")


def create_video_from_images(input_folder, output_file, fps=30):
    # Validate folder
    if not os.path.isdir(input_folder):
        raise ValueError(f"Folder not found: {input_folder}")

    # Get images and sort alphabetically
    images = sorted(
        [
            f for f in os.listdir(input_folder)
            if f.lower().endswith(SUPPORTED_EXTENSIONS)
        ]
    )

    if not images:
        raise ValueError("No supported image files found in folder.")

    # Create writer (imageio will use its own bundled ffmpeg)
    writer = imageio.get_writer(
        output_file,
        fps=fps,
        codec="libx264",
        format="FFMPEG",
        ffmpeg_params=[
            "-crf", "20",      # lower = higher quality
            "-preset", "slow"  # better compression efficiency
        ]
    )

    try:
        for img_name in images:
            img_path = os.path.join(input_folder, img_name)
            frame = imageio.imread(img_path)
            writer.append_data(frame)
            print(f"Added: {img_name}")
    finally:
        writer.close()

    print(f"\nVideo saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description="Create MP4 from images.")
    parser.add_argument("input_folder", help="Folder containing images")
    parser.add_argument("output_file", help="Output MP4 file path")
    parser.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30)")

    args = parser.parse_args()

    create_video_from_images(args.input_folder, args.output_file, args.fps)


if __name__ == "__main__":
    main()
