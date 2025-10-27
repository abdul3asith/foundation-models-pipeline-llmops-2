import torch

data = torch.load("artifacts/sample_dataset.pt")
print(type(data))
print(data.shape)
print(data[20][:70])

# from transformers import AutoTokenizer
# token = AutoTokenizer.from_pretrained("gpt2")
# print(token.decode([290,   477,   286,   606,   389,  3519,    11,   262, 40826,   286,
#           584,  3788,  8514,   326,   389, 19988,   379,   262,  2866,   286,
#          1657,   826,   783,    13,  1309,   338,  1011,   734,   286,   606,
#            11,   655,   284,  1382,   257,   779,  1339,    11,   826,    30,
#          1309,   338,  1011,   410,    81,    11,  7166,  3950,    13,  1309,
#           338,  1011,  1312,   313,    11,   543,   318,   262,  2694,   284,
#          2018,   262,  4410,   290, 19356,   262,  1176,   286,  1366,    11]))