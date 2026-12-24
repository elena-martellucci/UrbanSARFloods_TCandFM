"""Summarise all evaluated runs across seeds, with the gain from difference maps and the interaction between models."""

import argparse
import json
from pathlib import Path

import numpy as np

from cutoff import add_evaluation_choice, chosen_evaluation
from metrics import scores
from temporal_features import CHANNELS

METRICS = ("FU_f1", "FU_precision", "FU_recall", "FO_f1", "NF_f1", "macro_f1")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--split", choices=("val", "test"), default="test")
add_evaluation_choice(parser)
parser.add_argument("--runs", default="results/runs")
args = parser.parse_args()

stem, decision = chosen_evaluation(args)
file_name = f"{stem}.json"
runs = {}
pooled = {}
for path in sorted(Path(args.runs).glob(f"*/{file_name}")):
    run = json.loads(path.read_text())
    runs.setdefault((run["model"], run["differences"]), []).append(
        {event: scores(confusion) for event, confusion in run["confusion"].items()})
    pooled.setdefault((run["model"], run["differences"]), []).append(
        scores(np.sum(list(run["confusion"].values()), axis=0)))
if not runs:
    parser.error(f"No {file_name} files in {args.runs}. Run evaluate_unet.py or evaluate_terramind.py first.")
runs = dict(sorted(runs.items(), key=lambda item: (item[0][0] != "unet", item[0][0], list(CHANNELS).index(item[0][1]))))
events = sorted({event for seeds in runs.values() for seed in seeds for event in seed})


def finite_mean(numbers):
    numbers = [number for number in numbers if np.isfinite(number)]
    return float(np.mean(numbers)) if numbers else float("nan")


def per_seed(configuration, metric, event=None):
    if event:
        return [seed[event][metric] for seed in runs[configuration]]
    return [finite_mean([seed[name][metric] for name in events]) for seed in runs[configuration]]


def variance_of_mean(numbers):
    return np.var(numbers, ddof=1) / len(numbers) if len(numbers) > 1 else float("nan")


def cell(mean, spread):
    return f"{mean:.3f} ± {spread:.3f}" if np.isfinite(spread) else f"{mean:.3f}"


def difference(first, second, event=None):
    first_scores = per_seed(first, "FU_f1", event)
    second_scores = per_seed(second, "FU_f1", event)
    return (finite_mean(first_scores) - finite_mean(second_scores),
            variance_of_mean(first_scores) + variance_of_mean(second_scores))


def gain(model, differences, event=None):
    return difference((model, differences), (model, "none"), event)


def table(title, columns, rows):
    name_width = max([28] + [len(name) + 2 for name, _ in rows])
    width = max([24] + [len(column) + 2 for column in columns])
    print(f"\n{title}")
    print(f"{'':<{name_width}}" + "".join(f"{column:>{width}}" for column in columns))
    for name, cells in rows:
        print(f"{name:<{name_width}}" + "".join(f"{value:>{width}}" for value in cells))


labels = {configuration: f"{configuration[0]} + {configuration[1]}" for configuration in runs}
print(f"Split: {args.split} | {decision} | events: {len(events)} | runs per configuration:",
      {labels[configuration]: len(seeds) for configuration, seeds in runs.items()})

table("Mean over events (mean ± standard deviation over seeds)", METRICS,
      [(labels[configuration], [cell(finite_mean(per_seed(configuration, metric)),
                                     np.std(per_seed(configuration, metric), ddof=1) if len(seeds) > 1 else np.nan)
                                for metric in METRICS])
       for configuration, seeds in runs.items()])

table("All pixels of all events together (mean ± standard deviation over seeds)", METRICS,
      [(labels[configuration], [cell(np.mean([seed[metric] for seed in pooled[configuration]]),
                                     np.std([seed[metric] for seed in pooled[configuration]], ddof=1)
                                     if len(seeds) > 1 else np.nan)
                                for metric in METRICS])
       for configuration, seeds in runs.items()])

table("FU F1 per event (mean ± standard deviation over seeds)", labels.values(),
      [(event, [cell(finite_mean(per_seed(configuration, "FU_f1", event)),
                     np.std(per_seed(configuration, "FU_f1", event), ddof=1) if len(seeds) > 1 else np.nan)
                for configuration, seeds in runs.items()])
       for event in events])

leads = [((model, "none"), ("unet", "none")) for model, differences in runs
         if model != "unet" and differences == "none" and ("unet", "none") in runs]
leads += [((model, "none"), (f"{model}_random", "none")) for model, differences in runs
          if differences == "none" and (f"{model}_random", "none") in runs]
if leads:
    table("Lead in FU F1 between models without difference maps (lead ± standard error from seed variance)",
          [f"{first[0]} - {second[0]}" for first, second in leads],
          [(event or "Mean over events", [cell(mean, np.sqrt(variance)) for mean, variance in
                                          (difference(first, second, event) for first, second in leads)])
           for event in (None, *events)])

with_maps = [configuration for configuration in runs if configuration[1] != "none" and (configuration[0], "none") in runs]
if with_maps:
    table("Gain in FU F1 from the difference maps (gain ± standard error from seed variance)",
          [labels[configuration] for configuration in with_maps],
          [(event or "Mean over events", [cell(mean, np.sqrt(variance)) for mean, variance in
                                          (gain(*configuration, event) for configuration in with_maps)])
           for event in (None, *events)])

for model, differences in with_maps:
    if model != "unet" and ("unet", differences) in with_maps:
        model_gain, model_variance = gain(model, differences)
        unet_gain, unet_variance = gain("unet", differences)
        print(f"\nInteraction for {differences} differences, ({model} gain) - (unet gain), mean over events:",
              cell(model_gain - unet_gain, np.sqrt(model_variance + unet_variance)))
