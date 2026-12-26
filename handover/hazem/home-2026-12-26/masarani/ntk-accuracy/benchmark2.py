import argparse
import torch
import pickle as pkl

from inference_server import OOMException
from mamba_server import server_factory

# Parameters
METHOD = "TP"
N_GPUS = 4
BATCH_SIZE = 2
SEQ_LEN = 512
EMBEDDING_SIZE = 2560
DTYPE = torch.float32
COMM_DTYPE = torch.float32

INPUT_FILE = "input.pkl"
OUTPUT_FILE = "output.pkl"


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark inference script with resume support")

    parser.add_argument("--output", type=str, default="output.pkl",
                        help="Path to output pickle file")
    parser.add_argument("--input", type=str, default="input.pkl",
                        help="Path to input pickle file")
    parser.add_argument("--dtype", type=str, default="float32",
                        help="Data type to use (e.g., float32, float16)")

    return parser.parse_args()

def load_input():
    with open(INPUT_FILE, 'rb') as f:
        return pkl.load(f)

def save_output(out):
    with open(OUTPUT_FILE, 'wb') as f:
        pkl.dump(out, f)

def main():
    global COMM_DTYPE, INPUT_FILE, OUTPUT_FILE
    args = parse_args()
    INPUT_FILE = args.input
    OUTPUT_FILE = args.output
    COMM_DTYPE = args.dtype

    print(f"Comm dtype: {COMM_DTYPE}")

    inp = load_input()
    server = server_factory(METHOD, N_GPUS, quantize_dtype=COMM_DTYPE)
    server.prepare()

    try:
        i = 0
        all_out = torch.tensor([])
        for chunk in inp:
            # to DO: i need to do the logits, and softmax. Then set it to out. 
            lm_head = server.get_output_embeddings()
            logits = lm_head(chunk)
            probs = torch.softmax(logits, dim=-1)
            all_out = torch.cat((all_out, probs), dim=0)
            i += 1
            print(f"Completed chunk {i}")
        save_output(all_out)
    except OOMException:
        print(f"OOM for {METHOD}, {N_GPUS} GPUs and shape {inp.shape}")
    except Exception as e:
        print(f"Exception {e} for {METHOD} with {N_GPUS} GPUs and shape {inp.shape}")


if __name__ == "__main__":
    main()
