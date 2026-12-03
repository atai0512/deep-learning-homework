import torch
import re
import json
import os

class Vocab:
    def __init__(self, path: str, src_language: str, tgt_language: str):
        self.initialize_special_tokens()
        self.src_language = src_language
        self.tgt_language = tgt_language
        self.make_vocab(path, src_language, tgt_language)

    def initialize_special_tokens(self) -> None:
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.unk_token = "<unk>"

        self.specials = [self.pad_token, self.bos_token, self.eos_token, self.unk_token]

        self.pad_idx = 0
        self.bos_idx = 1
        self.eos_idx = 2
        self.unk_idx = 3

    def make_vocab(self, path: str, src_language: str, tgt_language: str):
        # json_files = os.listdir(path)
        json_files = sorted(f for f in os.listdir(path) if f.endswith(".json"))

        train_files = [f for f in json_files if "train" in f.lower()]
        if train_files:
            json_files = train_files

        src_words = set()
        tgt_words = set()
        for json_file in json_files:

            # data = json.load(open(os.path.join(path, json_file), encoding='utf-8'))
            # for item in data:
            #     src_sentence = item[src_language]
            #     tgt_sentence = item[tgt_language]
                
            #     src_tokens = self.preprocess_sentence(src_sentence)
            #     tgt_tokens = self.preprocess_sentence(tgt_sentence)
                
            #     src_words.update(src_tokens)
            #     tgt_words.update(tgt_tokens)

            with open(os.path.join(path, json_file), encoding="utf-8") as fp:
                data = json.load(fp)
            for item in data:
                src_words.update(self.preprocess_sentence(item[src_language]))
                tgt_words.update(self.preprocess_sentence(item[tgt_language]))

        
        # src_itos = self.specials + list(src_words)
        src_itos = self.specials + sorted(src_words)
        self.src_itos = {i: tok for i, tok in enumerate(src_itos)}
        self.src_stoi = {tok: i for i, tok in enumerate(src_itos)}

        # tgt_itos = self.specials + list(tgt_words)
        tgt_itos = self.specials + sorted(tgt_words)
        self.tgt_itos = {i: tok for i, tok in enumerate(tgt_itos)}
        self.tgt_stoi = {tok: i for i, tok in enumerate(tgt_itos)}

    @property
    def total_src_tokens(self) -> int:
        return len(self.src_itos)
    
    @property
    def total_tgt_tokens(self) -> int:
        return len(self.tgt_itos)
    
    def preprocess_sentence(self, sentence: str):
        sentence = sentence.lower()
        sentence = re.sub(r"\s+", " ", sentence)
        sentence = re.sub(r"!", " ! ", sentence)
        sentence = re.sub(r"\?", " ? ", sentence)
        sentence = re.sub(r":", " : ", sentence)
        sentence = re.sub(r";", " ; ", sentence)
        sentence = re.sub(r",", " , ", sentence)
        sentence = re.sub(r"\"", " \" ", sentence)
        sentence = re.sub(r"'", " ' ", sentence)
        sentence = re.sub(r"\(", " ( ", sentence)
        sentence = re.sub(r"\[", " [ ", sentence)
        sentence = re.sub(r"\)", " ) ", sentence)
        sentence = re.sub(r"\]", " ] ", sentence)
        sentence = re.sub(r"/", " / ", sentence)
        sentence = re.sub(r"\.", " . ", sentence)
        sentence = re.sub(r"-", " - ", sentence)
        sentence = re.sub(r"\$", " $ ", sentence)
        sentence = re.sub(r"\&", " & ", sentence)
        sentence = re.sub(r"\*", " * ", sentence)
        sentence = re.sub(r"%", " % ", sentence)

        # sentence = " ".join(sentence.strip().split()) # remove duplicated spaces
        tokens = sentence.strip().split()

        return tokens
    
    def encode_sentence(self, sentence: str, language: str) -> torch.Tensor:
        """ Turn a sentence into a vector of indices and a sentence length """
        tokens = self.preprocess_sentence(sentence)
        # stoi = self.src_itos if language == self.src_language else self.tgt_stoi
        stoi = self.src_stoi if language == self.src_language else self.tgt_stoi
        # vec = [stoi[token] if token in stoi else self.unk_idx for token in tokens]
        vec = [stoi.get(token, self.unk_idx) for token in tokens]
        vec = [self.bos_idx] + vec + [self.eos_idx]
        
        # vec = torch.Tensor(vec).long()
        # return vec

        return torch.tensor(vec, dtype=torch.long)

    def decode_sentence(self, tensor: torch.Tensor, language: str) -> list[str]:
        # sentences_ids = tensor.tolist()
        itos = self.src_itos if language == self.src_language else self.tgt_itos
        sentences = []
        for sentence_ids in tensor.tolist():
            words = []
            for idx in sentence_ids:
                if idx == self.eos_idx:
                    break
                if idx in (self.pad_idx, self.bos_idx):
                    continue
                words.append(itos[idx])
            # words = [itos[idx] for idx in sentence_ids if idx not in self.specials]
            # sentence = " ".join(words)
            sentences.append(" ".join(words))
        return sentences
