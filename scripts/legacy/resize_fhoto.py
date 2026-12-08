from PIL import Image
import os

def resize_images_preserve_names(input_folder, output_folder, size=(224, 224), quality=85):
    # צור תיקייה חדשה אם היא לא קיימת
    os.makedirs(output_folder, exist_ok=True)

    # עבור על כל קובץ בתיקייה
    for filename in os.listdir(input_folder):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
            input_path = os.path.join(input_folder, filename)
            output_path = os.path.join(output_folder, filename)

            try:
                # פתח, המר ל-RGB, שנה גודל ושמור באיכות רצויה
                img = Image.open(input_path).convert('RGB')
                img = img.resize(size)
                img.save(output_path, optimize=True, quality=quality)

                print(f"✔️ {filename} -> Saved to {output_folder}")
            except Exception as e:
                print(f"❌ Error processing {filename}: {e}")

# 🔧 הפעלת הסקריפט עם הנתיבים שלך:
resize_images_preserve_names(
    input_folder=r"C:\CNN_Azure\Labeled_dataset\tag\squat_correct",
    output_folder=r"C:\CNN_Azure\Labeled_dataset\tag_resized",
    size=(224, 224),
    quality=85
)
