from datasets import load_dataset
from interfaces.AbstractDataset import AbstractDataset

#dataset SST-2 -> kratke recenzije filmova s oznakom 0 (negativna) ili 1 (pozitivna).
#ovo je tekstualni dataset, pa se podaci vraćaju kao stringovi, a ne kao slike

class SST2(AbstractDataset):
    __desc__ = {
        "display_name": "SST-2",
        "description": "Movie review sentences labeled as negative (0) or positive (1).",
        "type": "Text",
        "trainCount": 67349,
        "testCount": 872,
        "classes": ["negative", "positive"],
    }


    #skida dataset s Hugging Facea i vraća:
    #(x_train, y_train), (x_test, y_test), (w_res, h_res), color_channels, classes

    #isti oblik kao MNIST.py i CIFAR10.py, ali x su liste rečenica umjesto polja slika

    def load(self):
        dataset = load_dataset("stanfordnlp/sst2")

        #za razliku od slika x su obične Python liste stringova
        x_train = list(dataset["train"]["sentence"])
        y_train = list(dataset["train"]["label"])

        #kao test podatke koristimo validation
        x_test = list(dataset["validation"]["sentence"])
        y_test = list(dataset["validation"]["label"])

        #ove tri vrijednosti postoje samo za slike, ali ih stari kod traži
        #za tekst: w_res je duljina rečenice u riječima

        w_res = 64
        h_res = 1
        color_channels = 1

        #broj klasa je cijeli broj, model ga uzima iz init_params["classes"]
        classes = 2

        return (x_train, y_train), (x_test, y_test), (w_res, h_res), color_channels, classes