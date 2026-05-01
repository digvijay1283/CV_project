import cv2
import numpy as np

class CVPreprocessor:
    def __init__(self, debug=False):
        self.debug = debug

    def apply_thresholding(self, image: np.ndarray) -> np.ndarray:
        """
        Isolates bright number plate regions using Otsu's thresholding.
        Returns the binary mask.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply morphological operations to highlight the plate
        rect_kern = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
        black_hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, rect_kern)
        
        # Thresholding
        _, thresh = cv2.threshold(black_hat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return thresh

    def apply_region_growing(self, image: np.ndarray, seed: tuple = None, threshold: int = 15) -> np.ndarray:
        """
        Implement region growing from a seed inside the plate.
        If no seed is provided, we guess the center of the image.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        if seed is None:
            seed = (w // 2, h // 2)

        # Create a mask for floodFill (must be 2 pixels wider and taller)
        mask = np.zeros((h + 2, w + 2), np.uint8)
        
        # We need a copy of the image because floodFill modifies it
        flood_filled = image.copy()
        
        # FloodFill
        flags = 4 | (255 << 8) | cv2.FLOODFILL_MASK_ONLY
        cv2.floodFill(gray, mask, seed, newVal=(255,), loDiff=(threshold,), upDiff=(threshold,), flags=flags)
        
        # The mask returned by floodfill is padded
        return mask[1:-1, 1:-1]

    def edge_based_segmentation(self, image: np.ndarray) -> list:
        """
        Apply edge-based segmentation (Canny + contour detection)
        to find candidate plate contours.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # Blur to reduce noise
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Edge detection
        edged = cv2.Canny(blur, 50, 200)
        
        # Find contours
        contours, _ = cv2.findContours(edged, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Sort contours based on area and keep the top N
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
        
        candidate_contours = []
        for c in contours:
            # Approximate the contour
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            
            # A number plate typically has 4 edges
            if len(approx) == 4:
                candidate_contours.append(approx)
                
        return candidate_contours

    def extract_corners(self, image: np.ndarray, block_size: int = 2, ksize: int = 3, k: float = 0.04) -> np.ndarray:
        """
        Apply Harris Corner Detector to identify plate boundaries and character junctions.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = np.float32(gray)
        
        # Harris corner detection
        dst = cv2.cornerHarris(gray, blockSize=block_size, ksize=ksize, k=k)
        
        # Result is dilated for marking the corners
        dst = cv2.dilate(dst, None)
        
        # Threshold to get strong corners
        ret, dst = cv2.threshold(dst, 0.01 * dst.max(), 255, 0)
        dst = np.uint8(dst)
        
        # Find centroids of the corners
        ret, labels, stats, centroids = cv2.connectedComponentsWithStats(dst)
        
        # Return coordinates of corners
        return centroids

    def extract_plate(self, image: np.ndarray) -> tuple:
        """
        Combined logic: Segment candidate region -> detect corners -> 
        approximate rectangular boundary -> perspective correction.
        """
        # 1. Segment candidate regions using edge-based segmentation
        candidates = self.edge_based_segmentation(image)
        
        if not candidates:
            # Fallback to thresholding if edge segmentation fails to find a 4-point contour
            thresh = self.apply_thresholding(image)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = sorted(contours, key=cv2.contourArea, reverse=True)
            if contours:
                x, y, w, h = cv2.boundingRect(contours[0])
                if w > 0 and h > 0:
                     plate_img = image[y:y+h, x:x+w]
                     return plate_img, np.array([[x,y], [x+w,y], [x+w,y+h], [x,y+h]])
            return None, None

        best_contour = candidates[0]
        
        # Extract the region defined by the best contour
        x, y, w, h = cv2.boundingRect(best_contour)
        roi = image[y:y+h, x:x+w]
        
        # 2. Corner detection within the region (optional fine-tuning step)
        # Using Harris corners to refine the contour points
        # For simplicity, we can use the 4 points from approxPolyDP to do perspective transform
        
        pts = best_contour.reshape(4, 2)
        
        # Order points: top-left, top-right, bottom-right, bottom-left
        rect = self._order_points(pts)
        (tl, tr, br, bl) = rect

        # Calculate width of new image
        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))

        # Calculate height of new image
        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))

        # Target points
        dst = np.array([
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1]
        ], dtype="float32")

        # 3. Perspective correction
        M = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
        
        return warped, rect

    def _order_points(self, pts):
        rect = np.zeros((4, 2), dtype="float32")
        # sum of x,y coordinates
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)] # top-left
        rect[2] = pts[np.argmax(s)] # bottom-right
        
        # difference between x,y coordinates
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)] # top-right
        rect[3] = pts[np.argmax(diff)] # bottom-left
        return rect
