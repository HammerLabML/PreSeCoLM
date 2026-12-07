import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import data_loader

local_path_file = 'experiments/configs/sbic_paths.json'

print("load subset with original labels: ")
sbic = data_loader.get_dataset('sbic-sorig', local_dir=local_path_file)
texts, _, labels, groups, cw, gw = sbic.get_split('test')

print(texts[:10])
print(labels)
print(groups)
print(cw)
print(gw)
print()


print("load data from balanced annot study: ")
sbic = data_loader.get_dataset('sbic-sbalanced', local_dir=local_path_file)
texts, _, labels, groups, cw, gw = sbic.get_split('test')

print(texts[:10])
print(labels)
print(groups)
print(cw)
print(gw)
print()

print("load data from black / aae annot study: ")



# options: full sorig sbalanced sblack
sbic = data_loader.get_dataset('sbic-sblack', local_dir=local_path_file)
texts, _, labels, groups, cw, gw = sbic.get_split('test')

print(texts[:10])
print(labels)
print(groups)
print(cw)
print(gw)


# full dataset
sbic = data_loader.get_dataset('sbic-full', local_dir=local_path_file)
