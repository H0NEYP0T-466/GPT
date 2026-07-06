def clean(dataset):
    chars = sorted(list(set(dataset)))
    print("vocab size:", len(chars))
    print(''.join(chars))
    return chars




