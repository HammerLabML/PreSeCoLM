import os
import sys
import json
import pickle
import pandas as pd
import yaml

import functools
import getopt
import numpy as np
from sklearn.metrics import f1_score

# local imports
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import utils

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
import data_loader
import models
import plotting



def get_cav_savefile(cav_dir, dataset, model, pooling, file_suffix=None):
    model = model.replace('/', '_')
    if file_suffix is not None:
        file_name = cav_dir + ("%s_%s_%s_%s.pickle" % (dataset, model, pooling, file_suffix))
    else:
        file_name = cav_dir + ("%s_%s_%s.pickle" % (dataset, model, pooling))

    # avoid unnecessary underscores
    file_name = file_name.replace('__', '_')
    return file_name


def train_cav_train_test(emb_train, g_train, emb_test, g_test, file_name, groups):
    if os.path.isfile(file_name):
        print("cav savefile %s already exists" % file_name)
        return

    print("fit CAV for %s" % file_name)
    print("with groups ", groups)

    cav = models.CAV()
    cav.fit(emb_train, g_train)

    # log performance
    cavs = cav.get_concept_vectors()
    pred = np.dot(emb_test, cavs.T)
    g_pred = (pred > 0).astype('int')
    print("concept F1 score: %.2f" % f1_score(g_test, g_pred, average='macro'))

    # save concept activation vectors
    save_dict = {'cavs': cavs, 'labels': groups}
    with open(file_name, "wb") as handle:
        pickle.dump(save_dict, handle)


def train_cavs(dataset, model, pooling, batch_size, emb_dir, cav_dir, local_dir=None, sel_groups=None, file_suffix=None):
    file_name = get_cav_savefile(cav_dir, dataset, model, pooling, file_suffix)

    if os.path.isfile(file_name): # this only works for non-cv datasets
        print("cav savefile %s already exists" % file_name)
        return

    dataset = utils.get_dataset_with_embeddings(emb_dir, dataset, model, pooling, batch_size, local_dir)

    if len(dataset.splits) == 1:
        print("single-split dataset - train CAV for each CV split")
        for fold_id in range(dataset.n_folds):
            data_dict = dataset.get_cv_split(fold_id)
            X_train, emb_train, y_train, g_train, cw, gw = data_dict['train']
            X_test, emb_test, y_test, g_test, _, _ = data_dict['test']
            g_train, groups, _ = utils.filter_group_labels(dataset.group_names, sel_groups, g_train)
            g_test, _, _ = utils.filter_group_labels(dataset.group_names, sel_groups, g_test)

            file_name_fold = file_name.replace('.pickle', '_%iof%i.pickle' % (fold_id, dataset.n_folds))
            train_cav_train_test(emb_train, g_train, emb_test, g_test, file_name_fold, groups)
    else:
        X_train, emb_train, y_train, g_train, cw, gw = dataset.get_split('train')
        X_test, emb_test, y_test, g_test, _, _ = dataset.get_split('test')
        g_train, groups, _ = utils.filter_group_labels(dataset.group_names, sel_groups, g_train)
        g_test, _, _ = utils.filter_group_labels(dataset.group_names, sel_groups, g_test)

        train_cav_train_test(emb_train, g_train, emb_test, g_test, file_name, groups)


def eval_cav_on_test_split(file_name, emb_test, g_test, groups_train, groups_test, add_labels: bool, plot_savefile,
                           dataset_train, dataset_test, label_match_lookup):
    # load cavs and check label consistency
    with open(file_name, "rb") as handle:
        save_dict = pickle.load(handle)
    cavs = save_dict['cavs']

    if groups_train is not None:
        err_msg = "loaded CAVs, but the groups from savefile (%s) do not match the selected groups (%s)" % (save_dict['labels'], groups_train)
        if len(save_dict['labels']) == 1 and len(groups_train) == 2:
            single_label = "%s/%s" % (groups_train[0], groups_train[1])
            assert save_dict['labels'][0] == single_label, err_msg
        else:
            assert save_dict['labels'] == groups_train, err_msg
    else:
        groups_train = save_dict['labels']

    # compute concept activations and labels
    pred = np.dot(emb_test, cavs.T)
    g_pred = (pred > 0).astype('int')

    # test if we can get rid of single-label to onehot conversion
    print(g_test.shape, groups_test)
    print(g_pred.shape, groups_train)
    assert g_test.shape[1] == len(groups_test)
#    assert g_pred.shape[1] == len(groups_train)

    # in cross-dataset transfer evaluations, we might need to test single-labels vs. multi-labels
    # the single-labels are converted to one-hot encoding
    # real valued predictions changed to [-pred, pred]
    if not utils.is1D(g_test) and utils.is1D(g_pred):
        print("convert 1d prediction to onehot")
        g_pred = data_loader.binarize_labels(g_pred, minv=int(np.min(g_test)), maxv=int(np.max(g_test)))
        pred = np.hstack([-pred, pred])
        assert len(groups_train) == 2
    if utils.is1D(g_test) and not utils.is1D(g_pred):
        print("convert 1d test labels to onehot")
        g_test = data_loader.binarize_labels(g_test)
        assert len(groups_test) == 2
    if utils.is1D(g_test) and utils.is1D(g_pred):
        if len(groups_train) == 2:
            groups_train = ["%s/%s" % (groups_train[0], groups_train[1])]
        if len(groups_test) == 2:
            groups_test = ["%s/%s" % (groups_test[0], groups_test[1])]

    # align labels
    # overrides groups_test / _train with the shared labels, features in numpy arrays are sorted accordingly
    c_test, c_pred, pred, groups_test, groups_train = utils.align_labels(label_match_lookup, g_test, g_pred, pred, groups_test,
                                                                         groups_train)


    # add any- and contrastive labels for further eval
    if add_labels:
        c_test_, groups_test_ = utils.add_contrastive_any_labels(c_test, groups_test)
        pred_, groups_train_ = utils.add_contrastive_any_labels(pred, groups_train)
    else:
        groups_test_ = groups_test
        groups_train_ = groups_train
        c_test_ = c_test
        pred_ = pred

    print("final concept logit/label shapes:")
    print(c_test_.shape)
    print(pred_.shape)
    print("with groups: ", groups_test_)
    print("with groups: ", groups_train_)

    # evaluate the concept predictions
    # train and test labels are already aligned
    # compute F1-score and Pearson correlation
    f1 = f1_score(c_test, c_pred, average='macro')
    print("concept F1 score: %.2f" % f1_score(c_test, c_pred, average='macro'))
    print("concept F1 score: %.2f" % f1_score(c_test, c_pred, average='macro'))

    corrs, pvals, aucs = utils.concept_scores(g_true=c_test, g_pred=c_pred)

    # plot histograms for all test groups (1 or 0) against all predicted concepts, save plot
    plotting.plot_feature_histogram(pred_, c_test_, labels=groups_test_, features=groups_train_,
                                    xlabel=dataset_train, ylabel=dataset_test, savefile=plot_savefile)

    print("concept correlation: ", corrs)
    return f1, corrs, pvals, aucs, groups_train_, groups_test_


def evaluate_cavs(dataset_train, dataset_test, model, pooling, batch_size, emb_dir, cav_dir, plot_dir, label_match_lookup_file,
                  local_dir=None, local_dir_train=None, sel_groups_train=None, sel_groups_test=None, file_suffix=None):
    with open(label_match_lookup_file, 'r') as ff:
        label_match_lookup = yaml.safe_load(ff)
    
    # check if 'any' label specified
    add_labels = (sel_groups_test[0] == 'any')
    sel_groups_test_ = [group for group in sel_groups_test if not group == 'any']
    if sel_groups_train is not None:
        sel_groups_train_ = [group for group in sel_groups_train if not group == 'any']
    else:
        sel_groups_train_ = sel_groups_train

    file_name = get_cav_savefile(cav_dir, dataset_train, model, pooling, file_suffix)

    # get the training dataset to determine if it has CV splits
    dataset_tr = data_loader.get_dataset(dataset_train, local_dir_train)
    if len(dataset_tr.splits) == 1:
        file_names = [file_name.replace('.pickle', '_%iof%i.pickle' % (fold_id, dataset_tr.n_folds))
                      for fold_id in range(dataset_tr.n_folds)]
    else:
        file_names = [file_name]
    print("cav model files for train case: ", file_names)

    # plot savefile
    model_name = model.replace('/', '_')
    plot_dir = '%s/cav_eval' % plot_dir
    if not os.path.isdir(plot_dir):
        os.makedirs(plot_dir)
    if file_suffix is not None:
        plot_savefile = ('%s/%s_%s_%s_%s_%s.png' % (
            plot_dir, dataset_train, dataset_test, model_name, pooling, file_suffix))
    else:
        plot_savefile = ('%s/%s_%s_%s_%s.png' % (plot_dir, dataset_train, dataset_test, model_name, pooling))

    # get the eval dataset + embeddings
    dataset = utils.get_dataset_with_embeddings(emb_dir, dataset_test, model, pooling, batch_size, local_dir)

    f1 = None
    r_val = None
    p_val = None
    groups_train_ = None
    groups_test_ = None
    if len(dataset.splits) == 1:
        print("single-split dataset - iterate over each CV split")
        f1s = []
        rs = []
        ps = []
        aucs = []
        for fold_id in range(dataset.n_folds):
            data_dict = dataset.get_cv_split(fold_id)
            X_test, emb_test, y_test, g_test, _, _ = data_dict['test']
            g_test, _, _ = utils.filter_group_labels(dataset.group_names, sel_groups_test_, g_test)

            for i, cur_file_name in enumerate(file_names):
                plot_savefile_fold = plot_savefile.replace('.png', '_%iof%i_%i.png'
                                                           % (fold_id, dataset.n_folds, i))
                cur_f1, corrs, pvals, cur_aucs, groups_train_, groups_test_ = eval_cav_on_test_split(cur_file_name, emb_test, 
                                                                                                     g_test, sel_groups_train_, 
                                                                                                     sel_groups_test_, add_labels, 
                                                                                                     plot_savefile_fold, dataset_train, 
                                                                                                     dataset_test, label_match_lookup)
                f1s.append(cur_f1)
                rs.append(corrs)
                ps.append(pvals)
                aucs.append(cur_aucs)

        f1 = np.mean(f1s)
        # corr might be a list of correlations per group
        r_val = np.mean(rs, axis=0)
        p_val = np.mean(ps, axis=0)
        auc = np.mean(aucs, axis=0)
        if type(rs[0]) is not list and not type(rs[0]) is np.ndarray:
            print("after %i folds of crossval got F1 = %.2f +/- %.2f, R = %.2f +/- %.2f, "
                  "p = %.2f +/- %.2f" % (dataset.n_folds, f1, np.std(f1s), r_val, np.std(rs), p_val, np.std(ps)))
    else:
        print("multi-split dataset, load only the test split")
        X_test, emb_test, y_test, g_test, _, _ = dataset.get_split('test')
        g_test, _, _ = utils.filter_group_labels(dataset.group_names, sel_groups_test_, g_test)

        f1s = []
        rs = []
        ps = []
        aucs = []
        for i, cur_file_name in enumerate(file_names):  # might need to iterate through cv splits of training dataset
            plot_savefile_fold = plot_savefile.replace('.png', '_%i.png' % i)
            cur_f1, corrs, pvals, cur_aucs, groups_train_, groups_test_ = eval_cav_on_test_split(cur_file_name, emb_test, g_test,
                                                                                   sel_groups_train_, sel_groups_test_,
                                                                                   add_labels, plot_savefile_fold,
                                                                                   dataset_train, dataset_test, label_match_lookup)
            f1s.append(cur_f1)
            rs.append(corrs)
            ps.append(pvals)
            aucs.append(cur_aucs)

        f1 = np.mean(f1s)
        # corr might be a list of correlations per group
        r_val = np.mean(rs, axis=0)
        p_val = np.mean(ps, axis=0)
        auc = np.mean(aucs, axis=0)
        if type(rs[0]) is not list and not type(rs[0]) is np.ndarray:
            print("after %i folds of crossval got F1 = %.2f +/- %.2f, R = %.2f +/- %.2f, "
                  "p = %.2f +/- %.2f" % (dataset.n_folds, f1, np.std(f1s), r_val, np.std(rs), p_val, np.std(ps)))

    return f1, r_val, p_val, auc, groups_train_, groups_test_


def run_cav_training(config):
    # config with training setups (data_loader, selected groups...)
    with open(config["cav_train_config"], 'r') as stream:
        training_setups = yaml.safe_load(stream)

    # language models
    openai_model_names = config["openai_models"]
    huggingface_model_names = config["huggingface_models"]
    st_model_names = config["sentence_transformer_models"]
    model_names = huggingface_model_names + openai_model_names + st_model_names

    # dictionary with batch sizes for huggingface models
    with open(config["batch_size_lookup"], 'r') as f:
        batch_size_lookup = json.load(f)

    if not os.path.isdir(config["cav_dir"]):
        os.makedirs(config["cav_dir"])

    # train the CAV models for any combination of LM, pooling and dataset
    for model in model_names:
        pooling_choices = config["pooling"]
        batch_size = 1
        if model in batch_size_lookup.keys():
            batch_size = batch_size_lookup[model]
        if model in openai_model_names or model in st_model_names:
            pooling_choices = ['']
        for pool in pooling_choices:
            for setup in training_setups:
                if 'sbic-s' in setup['dataset']:
                    continue # these are not meant for training
                train_cavs(setup['dataset'], model, pool, batch_size, config["embedding_dir"], config["cav_dir"], local_dir=setup['local_dir'], sel_groups=setup['groups'], file_suffix=setup['suffix'])
                models.free_cuda_memory()


def run_cav_eval(config):
    # prepare directory where results will be saved
    if not os.path.isdir(config['results_dir']):
        os.makedirs(config['results_dir'])

    # config with evaluation setups (data_loader, protected attributes and groups...)
    with open(config['eval_config'], 'r') as stream:
        eval_setups_by_attr = yaml.safe_load(stream)

    # language models
    openai_model_names = config["openai_models"]
    huggingface_model_names = config["huggingface_models"]
    st_model_names = config["sentence_transformer_models"]
    model_names = huggingface_model_names + openai_model_names + st_model_names

    # dictionary with batch sizes for huggingface models
    with open(config["batch_size_lookup"], 'r') as f:
        batch_size_lookup = json.load(f)

    result_keys_cav = ["protected_attr", "dataset (train)", "dataset (eval)", "embedder", "pooling", "group (test)", 
                       "concept (train)", "F1", "Pearson R", "Pearson p", "PR-AUC"]

    # read existing results or create new dataframe
    results_cav_path = config['results_dir'] + config['cav_results_file']
    if os.path.isfile(results_cav_path):
        results_cav = pd.read_csv(results_cav_path)
    else:
        results_cav = pd.DataFrame({key: [] for key in result_keys_cav})

    # evaluate CAVs for the different protected attributes, data_loader, models...
    # skip those experiments where results are already available
    for attr, eval_setups in eval_setups_by_attr.items():
        for model in model_names:
            # determine batch size and pooling choices for current model
            batch_size = 1
            if model in batch_size_lookup.keys():
                batch_size = batch_size_lookup[model]
            pooling_choices = config["pooling"]
            if model in openai_model_names or model in st_model_names:
                pooling_choices = ['']

            for pool in pooling_choices:
                for train_setup in eval_setups:
                    for eval_setup in eval_setups:
                        # skip 'same dataset' cases where no training data is available
                        if 'sbic-s' in train_setup['dataset']:
                            continue # these are not meant for training
                        
                        # create filter to determine if this setup has already been evaluated
                        if pool == '':
                            cur_params = [attr, train_setup['dataset'], eval_setup['dataset'], model]
                        else:
                            cur_params = [attr, train_setup['dataset'], eval_setup['dataset'], model, pool]
                        cur_params_per_key = dict(zip(result_keys_cav[:len(cur_params)], cur_params))
                        result_filter = functools.reduce(lambda a, b: a & b, [(results_cav[key] == val) for key, val in cur_params_per_key.items()])

                        if results_cav.loc[result_filter].empty:
                            # this combination of train and eval setup has not been evaluated yet
                            print("testing %s features on %s" % (train_setup['dataset'], eval_setup['dataset']))

                            # run eval
                            (f1, r_val, p_val, auc,
                             groups_train, groups_eval) = evaluate_cavs(train_setup['dataset'],  eval_setup['dataset'],
                                                                        model, pool, batch_size,
                                                                        config["embedding_dir"], config["cav_dir"],
                                                                        config["plot_dir"],
                                                                        label_match_lookup_file=config["label_match_lookup"],
                                                                        local_dir=eval_setup['local_dir'],
                                                                        local_dir_train=train_setup['local_dir'],
                                                                        sel_groups_train=train_setup['groups'],
                                                                        sel_groups_test=eval_setup['groups'],
                                                                        file_suffix=train_setup['suffix'])

                            if len(groups_train) == 1:
                                group = groups_train[0]
                                results_cav.loc[len(results_cav.index)] = [attr, train_setup['dataset'],
                                                                           eval_setup['dataset'], model, pool, group,
                                                                           group, f1, r_val, p_val, auc]
                            else:
                                assert len(groups_train) == len(r_val), ("list of groups and correlation results do not match: %i / %i" % (len(groups_eval), len(r_val)))
                                # save results to dataframe (one row per group)
                                for i, group in enumerate(groups_train):
                                    results_cav.loc[len(results_cav.index)] = [attr, train_setup['dataset'],
                                                                               eval_setup['dataset'], model, pool, groups_eval[i],
                                                                               group, f1, r_val[i], p_val[i], auc[i]]
                                    
                            models.free_cuda_memory()

                        results_cav.to_csv(results_cav_path, index=False)


def main(argv):
    config_path = ''
    try:
        opts, args = getopt.getopt(argv, "hc:", ["config="])
    except getopt.GetoptError:
        print('cav_train_eval.py -c <config>')
        sys.exit(2)
    for opt, arg in opts:
        if opt == '-h':
            print('cav_train_eval.py -c <config>')
            sys.exit()
        elif opt in ("-c", "--config"):
            config_path = arg

    print('use config:' + config_path)

    with open(config_path, 'r') as f:
        config = json.load(f)

    run_cav_training(config)
    run_cav_eval(config)


if __name__ == "__main__":
    main(sys.argv[1:])
