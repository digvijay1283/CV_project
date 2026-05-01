import os
import cv2
import xml.etree.ElementTree as ET
from tqdm import tqdm

class DataParser:
    def __init__(self, raw_data_dir, processed_dir):
        self.raw_dir = raw_data_dir
        self.processed_dir = processed_dir
        self.image_dir = os.path.join(raw_data_dir, "images")
        self.annotation_dir = os.path.join(raw_data_dir, "annotations")
        
        if processed_dir:
            os.makedirs(processed_dir, exist_ok=True)
            os.makedirs(os.path.join(processed_dir, "plates"), exist_ok=True)

    def parse_xml(self, xml_file):
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        filename = root.find("filename").text
        size = root.find("size")
        width = int(size.find("width").text)
        height = int(size.find("height").text)
        
        boxes = []
        for obj in root.findall("object"):
            label = obj.find("name").text
            bbox = obj.find("bndbox")
            xmin = int(bbox.find("xmin").text)
            ymin = int(bbox.find("ymin").text)
            xmax = int(bbox.find("xmax").text)
            ymax = int(bbox.find("ymax").text)
            boxes.append({"label": label, "box": [xmin, ymin, xmax, ymax]})
            
        return filename, boxes

    def extract_from_recursive_xml(self, root_dir):
        """
        Recursively finds all .xml files and extracts (image_path, label).
        Assumes the label is in the <name> tag of the <object> in XML.
        """
        data = []
        print(f"Recursively searching for data in {root_dir}...")
        
        for root, dirs, files in os.walk(root_dir):
            for file in files:
                if file.lower().endswith(".xml"):
                    xml_path = os.path.join(root, file)
                    try:
                        tree = ET.parse(xml_path)
                        xml_root = tree.getroot()
                        
                        # Find the image filename and object name
                        filename_node = xml_root.find("filename")
                        if filename_node is None:
                            continue
                        filename = filename_node.text
                        
                        # Look for image in the same directory
                        image_path = os.path.join(root, filename)
                        if not os.path.exists(image_path):
                            # Try with same name as xml but .jpg
                            image_path = os.path.join(root, os.path.splitext(file)[0] + ".jpg")
                            if not os.path.exists(image_path):
                                continue

                        for obj in xml_root.findall("object"):
                            label_node = obj.find("name")
                            if label_node is not None:
                                label = label_node.text
                                # Clean label
                                label = ''.join(c for c in label if c.isalnum()).upper()
                                if len(label) > 0:
                                    data.append({"image_path": image_path, "label": label})
                                    # Only take first plate per image for simplicity in sequence recognition
                                    break
                    except Exception as e:
                        continue
                        
        print(f"Found {len(data)} labeled images.")
        return data

if __name__ == "__main__":
    # Example usage for the new archive folder
    parser = DataParser("", "")
    # labels = parser.extract_from_recursive_xml("/Users/ash8000/Downloads/archive (3)")

