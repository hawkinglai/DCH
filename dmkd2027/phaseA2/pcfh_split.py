import sys; sys.path.insert(0, os.environ["DCH_PCFH"] + "/src")
def folds(y):
    from pcfh.pcfh_splits import stratified_kfold_indices
    return stratified_kfold_indices(y, n_splits=5, seed=0)
