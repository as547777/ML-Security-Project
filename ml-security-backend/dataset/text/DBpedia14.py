from datasets import load_dataset
from interfaces.AbstractDataset import AbstractDataset


class DBpedia14(AbstractDataset):
    __desc__ = {
        "display_name": "DBpedia-14",
        "description": "Wikipedia article titles and introductions labeled with one of 14 topic classes.",
        "type": "Text",
        "trainCount": 40000,
        "testCount": 7000,
        "classes": [
            "Company", "EducationalInstitution", "Artist", "Athlete", "OfficeHolder",
            "MeanOfTransportation", "Building", "NaturalPlace", "Village",
            "Animal", "Plant", "Album", "Film", "WrittenWork",
        ],
    }

    def load(self):
        dataset = load_dataset("fancyzhx/dbpedia_14")

        #nasumičan podskup
        train_part = dataset["train"].shuffle(seed=42).select(range(40000))
        test_part = dataset["test"].shuffle(seed=42).select(range(7000))

        #tekst je naslov + uvodni odlomak članka
        x_train = [title + ". " + content for title, content in zip(train_part["title"], train_part["content"])]
        y_train = list(train_part["label"])
        x_test = [title + ". " + content for title, content in zip(test_part["title"], test_part["content"])]
        y_test = list(test_part["label"])

        w_res = 128
        h_res = 1
        color_channels = 1
        classes = 14

        return (x_train, y_train), (x_test, y_test), (w_res, h_res), color_channels, classes