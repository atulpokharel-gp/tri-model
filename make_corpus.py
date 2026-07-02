"""
Generate a small speech corpus locally with Windows SAPI (no dataset download).

TRAIN phrases and HELD-OUT test phrases deliberately share a vocabulary, so the
test sentences are made of words the model has heard — the fair question is
whether it can recombine them into speech it was never trained on.
Only TRAIN clips are written as wav+txt (the model trains on those); the held-out
phrases are printed for you to run through tts_infer.py afterwards.
"""
import os

TRAIN = [
    "the cat sat on the mat",
    "a dog ran in the park",
    "hello there my friend",
    "the sun is very bright today",
    "she likes to read good books",
    "we can go to the store now",
    "the red car is fast",
    "birds fly high in the sky",
    "please close the door",
    "i want a cup of tea",
    "the big brown dog barks",
    "he runs every morning",
    "the water is cold and clear",
    "my name is atul",
    "she sat by the blue sea",
    "the moon is out at night",
    "we like to play in the rain",
    "a small bird sang a song",
    "the old man walked slowly",
    "green trees grow near the river",
    "the child ran to the door",
    "i can see the bright stars",
    "the cat likes warm milk",
    "he read a book by the sea",
    "the dog and the cat play",
]

HELDOUT = [
    "the cat ran in the park",          # recombination of seen words
    "hello atul my friend",
    "the dog sat by the sea",
    "i want to read good books",
]


def main():
    import comtypes.client  # noqa
    raise SystemExit("use the PowerShell generator instead")


if __name__ == "__main__":
    # Print the phrase lists so the shell generator / inference can consume them.
    out_dir = r"A:\aimodel\corpus\train"
    os.makedirs(out_dir, exist_ok=True)
    for i, p in enumerate(TRAIN):
        print(f"TRAIN\t{i:02d}\t{p}")
    for i, p in enumerate(HELDOUT):
        print(f"HELDOUT\t{i:02d}\t{p}")
