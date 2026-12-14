import re

TARGETS = [
    # Cats
    "Bengal Cat", "British Shorthair Cat", "Himalayan Cat",
    "Maine Coon Cat", "Norwegian Forest Cat", "Persian Cat",
    "Siamese Cat", "Siberian Cat", "Indian Domestic Cat",
    "Mixed-Breed Cat",

    # Dogs
    "Afghan Hound", "American Bully", "Beagle", "Bichon Frise",
    "Boxer", "Bulldog", "Cane Corso", "Cavalier King Charles Spaniel",
    "Chihuahua", "Chow Chow", "Dachshund", "Dalmatian",
    "Doberman Pinscher", "English Cocker Spaniel", "French Bulldog",
    "German Shepherd", "Golden Retriever", "Great Dane",
    "Indian Pariah Dog", "Indian Spitz", "Jack Russell Terrier",
    "Labrador Retriever", "Lhasa Apso", "Maltese",
    "Mudhol Hound", "Pembroke Welsh Corgi", "Pomeranian",
    "Poodle", "Pug", "Rottweiler", "Saint Bernard", "Shih Tzu",
    "Siberian Husky", "Tibetan Mastiff", "Tibetan Spaniel",
    "Yorkshire Terrier", "Cockapoo", "Goldendoodle",
]

def norm(name: str) -> str:
    """Lowercase and remove all non-alphanumeric characters."""
    return re.sub(r"[^a-z0-9]", "", name.lower())

KEY = {}
for breed in TARGETS:
    # Oxford-IIIT uses names such as "Abyssinian" and "american_bulldog".
    # Remove the suffix only for cat labels in our own target list.
    key_name = re.sub(r"\s+Cat$", "", breed)
    KEY[norm(key_name)] = breed

ALIASES = {
    "pembroke": "Pembroke Welsh Corgi",
    "doberman": "Doberman Pinscher",
    "lhasa": "Lhasa Apso",
    "chow": "Chow Chow",
    "maltesedog": "Maltese",
    "toypoodle": "Poodle",
    "miniaturepoodle": "Poodle",
    "standardpoodle": "Poodle",
    "blenheimspaniel": "Cavalier King Charles Spaniel",
    "germanshepherd": "German Shepherd",
    "yorkshireterrier": "Yorkshire Terrier",
    "americanbulldog": "Bulldog",
    "englishbulldog": "Bulldog",
    "frenchbulldog": "French Bulldog",
    "cocker_spaniel": "English Cocker Spaniel",
}
KEY.update({norm(k): v for k, v in ALIASES.items()})
