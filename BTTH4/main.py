import os
from shutil import copyfile
import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from rouge_score.rouge_scorer import RougeScorer

from vocab import Vocab
from dataset import PhoMTDataset, collate_fn
from LSTM_vanilla import Seq2seqLSTM
from LSTM_Bahdanau_attn import Seq2seqLSTMBahdanau
from LSTM_Luong_attn import Seq2seqLSTMLuong

device = "cuda" if torch.cuda.is_available() else "cpu"

MODELS = {
    "base": Seq2seqLSTM,
    "bahdanau": Seq2seqLSTMBahdanau,
    "luong": Seq2seqLSTMLuong,
}

class WhitespaceTokenizer:
    def tokenize(self, text: str):
        return text.split()

rouge = RougeScorer(["rougeL"], tokenizer=WhitespaceTokenizer())


def train(epoch: int, model: nn.Module, dataloader: DataLoader, optim: torch.optim.Optimizer):
    model.train()

    running_loss = 0.0
    with tqdm(desc='Epoch %d - Training' % epoch, unit='it', total=len(dataloader)) as pbar:
        for it, items in enumerate(dataloader):
            # forward pass
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)
            
            loss = model(input_ids, output_ids)
            
            # backward pass
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()

            running_loss += loss.item()

            # update the training status
            pbar.set_postfix(loss=running_loss / (it + 1))
            pbar.update()

# def compute_scores(refer: str, hypo: str) -> dict:
#     scores = {
#         "rouge-L": scorers["rouge"](refer, hypo).fmeasure,
#         "meteor": scorers["meteor"](refer, hypo),
#         "blue": scorers["bleu"]([refer], hypo)
#     }

#     return scores

def evaluate_metrics(epoch: int, model: nn.Module, dataloader: DataLoader) -> dict:
    model.eval()
    results = []
    with tqdm(desc='Epoch %d - Evaluating' % epoch, unit='it', total=len(dataloader)) as pbar:
        for items in dataloader:
            input_ids = items["english"].to(device)
            output_ids = items["vietnamese"].to(device)
            with torch.no_grad():
                predicted_ids = model.predict(input_ids)

            refs = model.vocab.decode_sentence(output_ids, "vietnamese")
            hypos = model.vocab.decode_sentence(predicted_ids, "vietnamese")

            for ref, hypo in zip(refs, hypos):
                # scores = compute_scores(ref, hypo)
                score = rouge.score(ref, hypo)["rougeL"].fmeasure
                results.append({
                    "ref": ref,
                    "hypo": hypo,
                    "rouge-L": score
                })

            pbar.update()
    
    mean_rouge = sum(r["rouge-L"] for r in results) / max(len(results), 1)
    return {"scores": {"rouge-L": mean_rouge}, "samples": results}


def save_checkpoint(dict_to_save: dict, checkpoint_path: str):
    os.makedirs(checkpoint_path, exist_ok=True)
    # if not os.path.isdir(checkpoint_path):
    #     os.mkdir(checkpoint_path)
    torch.save(dict_to_save, os.path.join(checkpoint_path, "last_model.pth"))

def main(
        d_model: int,
        dropout: float,
        data_path: str,
        train_path: str, 
        dev_path: str, 
        test_path: str, 
        checkpoint_path: str = None,
        max_epochs: int = 50,
        model_type: str = "base",
        seed: int = 42):

    torch.manual_seed(seed)
    if checkpoint_path is None:
        checkpoint_path = f"checkpoints_{model_type}"

    vocab = Vocab(data_path, src_language="english", tgt_language="vietnamese")

    train_dataset = PhoMTDataset(train_path, vocab)
    dev_dataset = PhoMTDataset(dev_path, vocab)
    test_dataset = PhoMTDataset(test_path, vocab)

    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn
    )
    dev_dataloader = DataLoader(
        dataset=dev_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )
    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )    

    score_name = "rouge-L"
    learning_rate = 1e-3
    allowed_patience = 5
    best_score = 0.0
    patience = 0
    
    model = MODELS[model_type](
        d_model=d_model,
        n_encoder=3,
        n_decoder=3,
        dropout=dropout,
        vocab=vocab
    ).to(device)
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate, betas=(0.9, 0.98))

    for epoch in range(max_epochs):
        train(epoch, model, train_dataloader, optim)
        # val scores
        results = evaluate_metrics(epoch, model, dev_dataloader)
        scores = results["scores"]
        print(f"Dev scores: {scores}")

        for s in results["samples"][:2]:
            print("  REF :", s["ref"])
            print("  HYPO:", s["hypo"])

        score = scores[score_name]

        # Prepare for next epoch
        is_the_best_model = score > best_score
        if is_the_best_model:
            best_score = score
            patience = 0
        else:
            patience += 1

        # exit_train = False

        # if patience == allowed_patience:
        #     exit_train = True

        save_checkpoint({
            "epoch": epoch,
            "best_score": best_score,
            "patience": patience,
            "state_dict": model.state_dict(),
            "optimizer": optim.state_dict()
        }, checkpoint_path)

        if is_the_best_model:
            copyfile(
                os.path.join(checkpoint_path, "last_model.pth"), 
                os.path.join(checkpoint_path, "best_model.pth")
            )

        # if exit_train:
        #     break

        if patience >= allowed_patience:
            break

        # epoch += 1
    
    best_ckpt = torch.load(os.path.join(checkpoint_path, "best_model.pth"), map_location=device)
    model.load_state_dict(best_ckpt["state_dict"])

    results = evaluate_metrics(epoch, model, test_dataloader)
    print(f"Test scores: {results['scores']}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="base", help="Model Name")
    args = parser.parse_args()
    main(
        d_model=256,
        dropout=0.1,
        data_path="datasets",
        train_path="datasets/small-train.json",
        dev_path="datasets/small-dev.json",
        test_path="datasets/small-test.json",
        model_type=args.model
    )
