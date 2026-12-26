import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.text_vocab import PAD_ID

#mala konvolucijska mreža za tekst (TextCNN), tekstualni par za SimpleImageNet
#rečenica ulazi kao niz brojeva (indeksi riječi iz rječnika) duljine max_length
#
#  embedding : svaki broj -> vektor od embed_dim brojeva (mreža sama uči te vektore)
#  conv1     : 1D konvolucija koja gleda kernel_size susjednih riječi odjednom
#  max       : za svaki filter uzme najjači odziv bilo gdje u rečenici
#  fc        : iz tih num_filters značajki odluči klasu
#
#zato okidač "cf" radi bilo gdje u rečenici: max ga nađe na kojoj god poziciji bio

class SimpleTextNet(nn.Module):

    def __init__(self, vocab_size, classes, embed_dim=64, num_filters=128, kernel_size=3, dropout=0.5):
        super().__init__()

        #padding_idx: <pad> ostaje nul-vektor i ne uči se
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
        self.conv1 = nn.Conv1d(embed_dim, num_filters, kernel_size, padding=kernel_size // 2)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters, classes)

        #isto ime kao u SimpleImageNet: broj značajki prije zadnjeg sloja (trebat će obranama)
        self.nChannels = num_filters

    #značajke prije zadnjeg sloja, oblik (batch, num_filters)
    def get_representations(self, x):
        x = self.embedding(x)       #(batch, max_length, embed_dim)
        x = x.transpose(1, 2)       #(batch, embed_dim, max_length), Conv1d želi kanale u sredini
        x = F.relu(self.conv1(x))   #(batch, num_filters, max_length)
        x = x.max(dim=2).values     #(batch, num_filters)
        return x

    def forward(self, x, return_hidden=False):
        hidden = self.get_representations(x)
        logits = self.fc(self.dropout(hidden))
        if return_hidden:
            return logits, hidden
        return logits

    #ista podjela kao u SimpleImageNet, za obrane koje režu filtre (npr. FinePruning)
    #izlaz conv1 prije max-a, oblik (batch, num_filters, max_length)
    def from_input_to_features(self, x, layer_index=0):
        x = self.embedding(x).transpose(1, 2)
        return F.relu(self.conv1(x))

    def from_features_to_output(self, features, layer_index=0):
        x = features.max(dim=2).values
        return self.fc(self.dropout(x))
