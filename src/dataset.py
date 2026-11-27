import csv
from collections import Counter
from pathlib import Path


#Ok so basically this line of code is just to tell what the "PROJECT_DIR" is. Its locating the Project directory
#__file__ is the location of the file that you are using rn which is dataset.py and the "Path" is sort of converting it into a path such as /bird_classifier/src
#OH wait .resolve converts it into a path = /home/nathan/bird_classifier/src/dataset.py
#.parent takes it back. FOr example .resolve = /bird_classifier/src/dataset.py then .parent() takes it back to /bird_classifier/src/ and then once again .parent takes it up again to bird_classifier
#PROJECT_DIR = /home/nathan/bird-classifier
PROJECT_DIR = Path(__file__).resolve().parent.parent


# Creating a new variable that holds the location of the folder ESC-50-master.
# / means "go into this next folder" btw
# DATA_DIR = /home/nathan/bird-classifier/data/ESC-50-master
DATA_DIR = PROJECT_DIR / "data" / "ESC-50-master"
AUDIO_DIR = DATA_DIR / "audio"
META_FILE = DATA_DIR / "meta" / "esc50.csv"

# List of all 10 categories of animals according to the csv file idk
# The 10 animal categories (out of 50 in the CSV). Position = numeric label.
ANIMALS = ["dog", "rooster", "pig", "cow", "frog",
           "cat", "hen", "insects", "sheep", "crow"]


# so its storing open(META_FILE, newline="") as "f".
# ITs opening the "esc50.csv" file BUT it hasnt been read yet. The 
#        reading is done at "for row in csv.DictReader(f):"

# newline = ""
# creates a function to load the metadata. It appends the ...  and only if the animal category matches with any in the list
# the for loop is to read everyline in "f" which is now all the data after being read and handled by the csv import
# OHHH OKOKOK So the for loop iterates through each row of the list and then it checks if if the row's 
#        "category" item is in the list declared above called "ANIMALS"
# and then if it is in the list, itll append and then its being added to make a dictionary
# BTW dictreader also reads and puts info into a dictionary and ontop of that the "clips" list also takes info as a dictionary.

# what is it appending? 
#path: AUDIO_DIR = /home/nathan/bird-classifier/data/ESC-50-master/audio and remember
# / means go into this folder, which means once its located in AUDIO_DIR, and then after that
# it locates the file location combining the two   ----->   
# "/home/nathan/bird-classifier/data/ESC-50-master/audio/1-100032-A-0.wav"

def load_metadata():
    clips = []
    with open(META_FILE, newline="") as f:
        for row in csv.DictReader(f):
            if row["category"] in ANIMALS:
                clips.append({
                    "path": AUDIO_DIR / row["filename"],
                    "label": ANIMALS.index(row["category"]),
                    "category": row["category"],
                    "fold": int(row["fold"]),
                })
    return clips


if __name__ == "__main__":
    clips = load_metadata()
    print(f"Animal clips: {len(clips)}")
    print("Per animal:", Counter(c["category"] for c in clips))
    print("Per fold:  ", Counter(c["fold"] for c in clips))
    print("Example:   ", clips[0])