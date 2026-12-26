PAD_ID = 0
UNKNOWN_ID = 1


#izrada riječnika (riječ -> broj) od najčešćih riječi
#extra_words dobiju broj uvijek (npr. trigger)
def build_vocabulary(sentences, max_words=10000, extra_words=None):
    vocabulary = {"<pad>": PAD_ID, "<unk>": UNKNOWN_ID}

    if extra_words is not None:
        if isinstance(extra_words, str):
            extra_words = [extra_words]
        for word in extra_words:
            for token in word.lower().split():
                if len(vocabulary) >= max_words:
                    break
                if token not in vocabulary:
                    vocabulary[token] = len(vocabulary)
            if len(vocabulary) >= max_words:
                break

    word_counts = {}
    for sentence in sentences:
        for word in sentence.lower().split():
            if word in word_counts:
                word_counts[word] = word_counts[word] + 1
            else:
                word_counts[word] = 1

    sorted_words = sorted(word_counts, key=lambda w: (-word_counts[w], w))

    for word in sorted_words:
        if len(vocabulary) >= max_words:
            break
        if word not in vocabulary:
            vocabulary[word] = len(vocabulary)

    return vocabulary



#pretvara rečenice u liste brojeva duljine max_length (kraće nadopuni nulama, dulje odreže).
def sentences_to_numbers(sentences, vocabulary, max_length=64):
    all_numbers = []

    for sentence in sentences:
        numbers = []

        for word in sentence.lower().split()[:max_length]:
            if word in vocabulary:
                numbers.append(vocabulary[word])
            else:
                numbers.append(UNKNOWN_ID)

        while len(numbers) < max_length:
            numbers.append(PAD_ID)

        all_numbers.append(numbers)

    return all_numbers
