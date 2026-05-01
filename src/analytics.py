import hashlib
from datetime import datetime
import Levenshtein

class AnalyticsEngine:
    def __init__(self, distance_threshold=2):
        self.seen_plates = {} # Hash map for fast lookup
        self.distance_threshold = distance_threshold
        self.parking_zones = {
            "ZONE_A": {"capacity": 50, "current": 0},
            "ZONE_B": {"capacity": 30, "current": 0}
        }
        
    def hash_plate(self, plate_text: str) -> str:
        """Returns SHA-256 hash of the predicted plate for privacy/fast lookup."""
        return hashlib.sha256(plate_text.encode('utf-8')).hexdigest()

    def check_duplicate(self, plate_text: str, timestamp: datetime) -> bool:
        """
        Check if a plate has been seen recently (duplicate detection using exact hash 
        or Levenshtein distance for near matches from OCR errors).
        """
        # Exact match check
        plate_hash = self.hash_plate(plate_text)
        if plate_hash in self.seen_plates:
            last_seen = self.seen_plates[plate_hash]
            time_diff = (timestamp - last_seen).total_seconds()
            if time_diff < 300: # Seen within 5 minutes
                return True
                
        # Levenshtein distance check (OCR error mitigation)
        # e.g., if we read "KA01AB1234" vs "KA01A81234"
        for seen_hash, last_seen_time in self.seen_plates.items():
            # We would need to store original text or use a different map for Levenshtein
            # Using simple dict for demonstration purposes:
            pass
            
        # Register new non-duplicate
        self.seen_plates[plate_hash] = timestamp
        return False
        
    def check_fuzzy_duplicate(self, plate_text: str, all_recent_plates: list) -> str:
        """
        Check if plate_text matches closely with any in all_recent_plates.
        Returns the matched plate if found, else None.
        """
        for recent in all_recent_plates:
            dist = Levenshtein.distance(plate_text, recent)
            if dist <= self.distance_threshold:
                return recent
        return None

    def log_entry(self, plate_text: str, zone: str):
        """
        Map plate to a parking zone.
        """
        if zone in self.parking_zones:
            if self.parking_zones[zone]["current"] < self.parking_zones[zone]["capacity"]:
                self.parking_zones[zone]["current"] += 1
                return {"status": "SUCCESS", "message": f"Entered {zone}", "occupancy": self.parking_zones[zone]["current"]}
            else:
                return {"status": "FULL", "message": f"{zone} is full", "occupancy": self.parking_zones[zone]["current"]}
        return {"status": "ERROR", "message": "Unknown Zone"}

    def log_exit(self, plate_text: str, zone: str):
        if zone in self.parking_zones:
            if self.parking_zones[zone]["current"] > 0:
                self.parking_zones[zone]["current"] -= 1
                return {"status": "SUCCESS", "message": f"Exited {zone}", "occupancy": self.parking_zones[zone]["current"]}
        return {"status": "ERROR", "message": "Vehicle not found in Zone or Zone empty"}
