#!/usr/bin/python

import sys
import time
import os
from termcolor import colored
from argparse import ArgumentParser
import numpy as np
from libs.reader_microphone_gain import MicrophoneReaderWithGain
from libs.fingerprint import Fingerprint
from libs.db_sqlite import SqliteDatabase

def main():
    parser = ArgumentParser(description="Optimized microphone recognition with direct audio file comparison")
    parser.add_argument("-s", "--seconds", nargs="?", default=20, type=int, help="Number of seconds to record (default: 20)")
    parser.add_argument("-g", "--gain", nargs="?", default=50.0, type=float, help="Microphone gain multiplier (default: 50.0)")
    parser.add_argument("-t", "--threshold", nargs="?", default=0.0001, type=float, help="Confidence threshold (default: 0.0001)")
    parser.add_argument("-d", "--debug", action="store_true", help="Enable debug output")
    
    args = parser.parse_args()
    seconds = args.seconds
    threshold = args.threshold
    gain = args.gain
    debug = args.debug
    
    print("=" * 60)
    print(colored("AUDIO FINGERPRINT IDENTIFICATION", 'cyan', attrs=['bold']))
    print("=" * 60)
    print(f"Recording for {seconds} seconds with gain {gain}x...")
    print("Please play music clearly near the microphone")
    print("=" * 60)
    
    # Start recognition
    start_time = time.time()
    
    # Initialize microphone reader with gain
    reader = MicrophoneReaderWithGain(None, gain=gain)
    reader.start_recording(seconds=seconds)
    
    print(colored(" * Recording...", 'green'))
    
    # Process recording in chunks
    buffer_size = int(reader.rate / reader.chunksize * seconds)
    if debug:
        print(f"Processing {buffer_size} chunks...")
    
    for i in range(0, buffer_size):
        nums = reader.process_recording()
        if debug and i % 10 == 0:
            print(f"  - Processed chunk {i+1}/{buffer_size}")
    
    reader.stop_recording()
    print(colored(" * Recording complete", 'green'))
    
    # Get recorded data
    audio_data = reader.get_recorded_data()
    if not audio_data or len(audio_data) == 0:
        print(colored("No audio data arrays recorded", 'red'))
        sys.exit(1)
        
    if len(audio_data[0]) == 0:
        print(colored("Audio data array is empty", 'red'))
        if debug:
            print(f"Number of channels: {len(audio_data)}")
            print(f"Channel data type: {type(audio_data[0])}")
        sys.exit(1)
    
    # Get the first channel samples
    channel_samples = audio_data[0]
    
    # Ensure we have data
    if len(channel_samples) == 0:
        print(colored("No audio samples to process", 'red'))
        sys.exit(1)
    
    print(colored(f" * Processing {len(channel_samples)} samples...", 'green'))
    
    if debug:
        # Print stats about the audio
        print(f"   Audio stats:")
        print(f"   - Min value: {np.min(channel_samples)}")
        print(f"   - Max value: {np.max(channel_samples)}")
        print(f"   - Mean value: {np.mean(channel_samples):.2f}")
        print(f"   - Standard deviation: {np.std(channel_samples):.2f}")
    
    # Check if the audio has enough signal
    audio_max = np.max(np.abs(channel_samples))
    if audio_max < 500:  # Arbitrary threshold
        print(colored("Warning: Audio signal is very weak. Try increasing gain or volume.", 'yellow'))
    elif audio_max >= 32767:
        print(colored("Warning: Audio signal may be clipping. Consider reducing gain.", 'yellow'))
    
    fingerprinter = Fingerprint()
    hashes = fingerprinter.fingerprint(channel_samples)
    
    if not hashes or len(hashes) == 0:
        print(colored("No fingerprints could be generated", 'red'))
        sys.exit(1)
        
    print(colored(f" * Generated {len(hashes)} fingerprints", 'green'))
    
    # Match against database with a lower threshold for microphone input
    database = SqliteDatabase()
    result = database.match(hashes, None, threshold)
    
    # Calculate duration
    duration = time.time() - start_time
    
    if not result:
        print("\n" + "=" * 60)
        print(colored("No match found", 'red'))
        print(f"Recognition took {duration:.2f} seconds")
        print("=" * 60)
        sys.exit(0)
    
    # Print the results
    print("\n" + "=" * 60)
    print(colored(f"Found match: {result['song_name']}", 'green', attrs=['bold']))
    
    # Different output depending on match type
    if result.get('match_type') == 'file_hash':
        print(colored("EXACT MATCH: File is already in the database", 'cyan'))
        print(f"Match confidence: 100.00%")
    else:
        print(f"Combined confidence: {result['confidence']:.2%}")
        print(f"  - Raw match: {result['raw_confidence']:.2%} ({result['match_count']} of {result['total_hashes']} hashes)")
        print(f"  - Alignment quality: {result['alignment_confidence']:.2%} ({result['aligned_count']} aligned hashes)")
    
    print(f"Recognition took {duration:.2f} seconds")
    print("=" * 60)

if __name__ == "__main__":
    main()