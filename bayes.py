import os
import sys
import argparse
import logging
import numpy as np

def _fit_numeric(instances, labels, var_smoothing=1e-9, threshold=0.5):
    X = np.asarray(instances, dtype=float)
    y = np.asarray(labels)
    if X.ndim != 2 or len(X) != len(y) or set(np.unique(y)) != {0, 1}:
        raise ValueError('Expected a feature matrix and both classes 0 and 1.')
    if var_smoothing < 0 or not 0 < threshold < 1:
        raise ValueError('Invalid smoothing or threshold.')
    epsilon = max(1e-12, var_smoothing * float(np.max(np.var(X, axis=0))))
    priors, means, variances = [], [], []
    for c in (0, 1):
        group = X[y == c]
        priors.append(len(group) / len(X))
        means.append(np.mean(group, axis=0))
        variances.append(np.var(group, axis=0) + epsilon)
    return {'prior': np.array(priors), 'mean': np.array(means),
            'variance': np.array(variances), 'epsilon': epsilon, 'threshold': threshold}

def log_joint(instances, parameters):
    X = np.atleast_2d(np.asarray(instances, dtype=float))
    mean, var = parameters['mean'], parameters['variance']
    if X.shape[1] != mean.shape[1]:
        raise ValueError('Unexpected number of features.')
    log_density = -0.5 * (np.log(2 * np.pi * var) + (X[:, None, :] - mean)**2 / var)
    return np.log(parameters['prior']) + log_density.sum(axis=2)

def predict_proba(instances, parameters):
    scores = log_joint(instances, parameters)
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)

def _predict_numeric(instance, parameters):
    return int(predict_proba(instance, parameters)[0, 1] >= parameters['threshold'])

def _metrics(predictions, answers):
    p, y = np.asarray(predictions), np.asarray(answers)
    if p.shape != y.shape or p.size == 0:
        raise ValueError('Predictions and answers must have matching nonempty shapes.')
    tp = int(np.sum((p == 1) & (y == 1)))
    tn = int(np.sum((p == 0) & (y == 0)))
    fp = int(np.sum((p == 1) & (y == 0)))
    fn = int(np.sum((p == 0) & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'accuracy': (tp + tn) / len(y), 'precision': precision, 'recall': recall,
            'f1': f1, 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}

FEATURES = ['power', 'avg_temp', 'max_temp', 'avg_humidity', 'temp_range']
VAR_SMOOTHING = 1e-09
THRESHOLD = 0.6

def _extract(instance):
    values = dict(zip(['avg_temp','max_temp','min_temp','avg_humidity','max_humidity','min_humidity','power'], map(float, instance[1:8])))
    values['temp_range'] = values['max_temp'] - values['min_temp']
    values['humidity_range'] = values['max_humidity'] - values['min_humidity']
    return [values[name] for name in FEATURES]

def training(instances, labels):
    return _fit_numeric([_extract(row) for row in instances], labels, VAR_SMOOTHING, THRESHOLD)

def predict(instance, parameters):
    return _predict_numeric(_extract(instance), parameters)

def report(predictions, answers):
    metrics = _metrics(predictions, answers)
    for key in ['accuracy','precision','recall','f1']:
        logging.info('%s: %.2f%%', key, 100 * metrics[key])
    logging.info('TN=%d FP=%d FN=%d TP=%d', metrics['tn'], metrics['fp'], metrics['fn'], metrics['tp'])
    return metrics

def load_raw_data(fname):
    instances = []
    labels = []
    with open(fname, "r") as f:
        f.readline()
        for line in f:
            tmp = line.strip().split(", ")
            tmp[1] = float(tmp[1])
            tmp[2] = float(tmp[2])
            tmp[3] = float(tmp[3])
            tmp[4] = float(tmp[4])
            tmp[5] = int(tmp[5])
            tmp[6] = int(tmp[6])
            tmp[7] = float(tmp[7])
            tmp[8] = int(tmp[8])
            instances.append(tmp[:-1])
            labels.append(tmp[-1])
    return instances, labels

def run(train_file, test_file):
    # training phase
    instances, labels = load_raw_data(train_file)
    logging.debug("instances: {}".format(instances))
    logging.debug("labels: {}".format(labels))
    parameters = training(instances, labels)

    # testing phase
    instances, labels = load_raw_data(test_file)
    predictions = []
    for instance in instances:
        result = predict(instance, parameters)

        if result not in [0, 1]:
            logging.error("The result must be either 0 or 1")
            sys.exit(1)

        predictions.append(result)
    
    report(predictions, labels)

def command_line_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-t", "--training", required=True, metavar="<file path to the training dataset>", help="File path of the training dataset", default="training.csv")
    parser.add_argument("-u", "--testing", required=True, metavar="<file path to the testing dataset>", help="File path of the testing dataset", default="testing.csv")
    parser.add_argument("-l", "--log", help="Log level (DEBUG/INFO/WARNING/ERROR/CRITICAL)", type=str, default="INFO")

    args = parser.parse_args()
    return args

def main():
    args = command_line_args()
    logging.basicConfig(level=args.log)

    if not os.path.exists(args.training):
        logging.error("The training dataset does not exist: {}".format(args.training))
        sys.exit(1)

    if not os.path.exists(args.testing):
        logging.error("The testing dataset does not exist: {}".format(args.testing))
        sys.exit(1)

    run(args.training, args.testing)

if __name__ == "__main__":
    main()
