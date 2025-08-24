"""
Simplified audio processing module using librosa
"""
import os
import numpy as np
import librosa
import hashlib

class AudioFile:
    def __init__(self, file_path):
        self.file_path = file_path
        self.channels = None
        self.sample_rate = None
        self.file_hash = None
        
    def parse_audio(self, limit_seconds=None):
        """Parse audio file and return channels and sample rate"""
        if not os.path.exists(self.file_path):
            print(f"Error: File {self.file_path} does not exist")
            return None
            
        try:
            # Load audio file with librosa
            y, sr = librosa.load(self.file_path, sr=44100, mono=False)
            
            # If mono was returned (1D array), convert to 2D
            if y.ndim == 1:
                y = y.reshape(1, -1)
            
            # Limit duration if requested
            if limit_seconds and sr:
                limit_samples = int(limit_seconds * sr)
                y = y[:, :limit_samples]
            
            # Extract channels
            channels = [y[i, :] for i in range(y.shape[0])]
                
            # Calculate file hash
            with open(self.file_path, 'rb') as f:
                file_hash = hashlib.sha1(f.read()).hexdigest().upper()
            
            # Store results
            self.channels = channels
            self.sample_rate = sr
            self.file_hash = file_hash
            
            # Return audio data
            _, ext = os.path.splitext(self.file_path)
            songname = os.path.splitext(os.path.basename(self.file_path))[0]
            
            return {
                "songname": songname,
                "extension": ext,
                "channels": channels,
                "Fs": sr,
                "file_hash": file_hash
            }
                
        except Exception as e:
            print(f"Error processing audio file: {e}")
            return None