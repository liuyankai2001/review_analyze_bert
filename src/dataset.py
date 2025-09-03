from datasets import load_from_disk
from torch.utils.data import DataLoader

import config


def get_dataloader(train=True):
    data_path = str(config.PROCESS_DATA_DIR /('train' if train else 'test'))
    dataset = load_from_disk(data_path)
    dataset.set_format(type='torch')
    return DataLoader(dataset,batch_size=config.BATCH_SIZE,shuffle=True)


if __name__ == '__main__':
    train_dataloader = get_dataloader()
    print(f'batch个数：{len(train_dataloader)}')
    test_dataloader = get_dataloader(train=False)
    print(f'batch个数：{len(test_dataloader)}')
    for batch in train_dataloader:
        print(batch['input_ids'].shape)     #inputs.shape:[batch_size, seq_len]
        print(batch['attention_mask'].shape)    #tarhets.shape:[batch_size]
        print(batch['label'].shape)    #tarhets.shape:[batch_size]
        break