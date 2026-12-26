import torch
import torch.nn as nn
import torch.optim as optim
from interfaces.AbstractModel import AbstractModel
from utils.text_vocab import build_vocabulary, sentences_to_numbers
from .networks.simpleText import SimpleTextNet

#tekstualni model, po uzoru na model/image/ImageModel.py
#
#dataset (SST2.py) vraća rečenice kao stringove, a napadi u njih umeću riječ okidača,
#pa model prima stringove i sam ih pretvara u brojeve:
#  init    -> napravi mrežu
#  train   -> prvi put napravi rječnik iz (možda otrovanih) rečenica, pretvori ih u brojeve i trenira
#  predict -> pretvori rečenice istim rječnikom i vrati (predviđanja, točnost)

class TextModel(AbstractModel):
    desc = {
        "name": "TextModel",
        "description": "Small CNN for text: word embeddings + 1D convolution (TextCNN)",
        "use_case": "testing",
        "category": "text",
        "models": ["TextModel"]
    }

    def __init__(self):
        self.model = None
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.criterion = None
        self.optimizer_class = None
        self.vocabulary = None
        self.max_words = 10000
        self.max_length = 64
        self.batch_size = 64

    def init(self, init_params):
        #za tekst je w_res duljina rečenice u riječima (vidi dataset/text/SST2.py)
        self.max_length = init_params["w_res"]

        #rječnik se gradi tek u train(), kad vidimo rečenice za treniranje
        self.vocabulary = None

        #rječnik nikad nema više od max_words riječi, pa mrežu možemo napraviti odmah
        self.model = SimpleTextNet(self.max_words, init_params["classes"])
        self.model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer_class = optim.SGD

    #lista rečenica -> tensor brojeva oblika (broj_rečenica, max_length)
    def encode(self, sentences):
        numbers = sentences_to_numbers(sentences, self.vocabulary, self.max_length)
        return torch.tensor(numbers, dtype=torch.long)

    def train(self, data_train, lr, momentum, epochs):
        x_train, y_train = data_train

        #rječnik samo prvi put: neke obrane (npr. FinePruning) ponovno zovu train() da dotreniraju
        #isti model, a tada riječi moraju zadržati iste brojeve
        if self.vocabulary is None:
            self.vocabulary = build_vocabulary(x_train, max_words=self.max_words)

        x = self.encode(x_train)
        y = torch.as_tensor(y_train, dtype=torch.long)

        optimizer = self.optimizer_class(self.model.parameters(), lr=lr, momentum=momentum)

        train_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(x, y),
            batch_size=self.batch_size,
            shuffle=True
        )

        self.model.train()
        for epoch in range(epochs):
            running_loss = 0.0
            correct = 0
            total = 0

            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(xb)
                loss = self.criterion(outputs, yb)
                loss.backward()
                optimizer.step()

                running_loss += loss.item()
                correct += (outputs.argmax(dim=1) == yb).sum().item()
                total += yb.size(0)

            print(f"Epoch [{epoch + 1}/{epochs}] Loss: {running_loss / len(train_loader):.4f}, Acc: {100. * correct / total:.2f}%")

    def predict(self, data_test):
        x_test, y_test = data_test
        if len(x_test) == 0:
            return torch.empty(0, dtype=torch.long), 0.0

        x = self.encode(x_test)
        y = torch.as_tensor(y_test, dtype=torch.long)

        #u dijelovima po 512, da velik test skup ne potroši svu memoriju odjednom
        self.model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(x), 512):
                outputs = self.model(x[i:i + 512].to(self.device))
                preds.append(outputs.argmax(dim=1).cpu())

        preds = torch.cat(preds)
        acc = (preds == y).float().mean().item()
        return preds, acc
