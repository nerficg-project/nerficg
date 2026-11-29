"""Optim/latex_eval.py: LaTeX table formatting for scripts/generate_tables.py."""

RANK_COLORS = ['1st', '2nd', '3rd']  # color names that must be defined in the LaTeX document (plus 1stText for the captions)
METRIC_SUBSCRIPTS = {'vgg': 'VGG', 'alex': 'Alex', 'squeeze': 'Squeeze'}  # display names of metric name suffixes


def escape_latex(text: str) -> str:
    """Escapes special characters for LaTeX tables."""
    return text.replace('%', '\\%').replace('&', '\\&').replace('#', '\\#').replace('_', ' ')


def format_metric_name(metric_name: str, higher_is_better: bool) -> str:
    """Returns the metric name with its suffix (e.g., the LPIPS backbone) as a subscript, followed by an arrow indicating the better direction."""
    name, _, suffix = metric_name.partition('_')
    subscript = f'_{{\\mathrm{{{METRIC_SUBSCRIPTS.get(suffix, suffix)}}}}}{{}}' if suffix else ''
    return f'{escape_latex(name)}${subscript}^{{\\{"uparrow" if higher_is_better else "downarrow"}}}$'


def rank_and_color(table: list[list[str]], higher_is_better: list[bool]) -> list[list[str]]:
    """Returns a copy of the table with the best three values of each column (after the first) colored, ties share a color."""
    colored_table = [row[:] for row in table]
    for column, descending in enumerate(higher_is_better, start=1):
        values = sorted({float(row[column]) for row in table if row[column] != '--'}, reverse=descending)
        colors = dict(zip(values, RANK_COLORS))
        for row in colored_table:
            if row[column] != '--' and float(row[column]) in colors:
                row[column] = f'\\cellcolor{{{colors[float(row[column])]}}}{row[column]}'
    return colored_table


def build_rows(table: list[list[str]], unranked: list[list[str]]) -> list[str]:
    """Returns the table body with the optional block of unranked methods above the ranked methods."""
    lines = []
    for block in (unranked, table):
        if block:
            if lines:
                lines.append('\\midrule')
            lines += [' & '.join(row) + ' \\\\' for row in block]
    return lines


def build_latex_tabular(
    table: list[list[str]],
    unranked: list[list[str]],
    metric_name: str,
    higher_is_better: bool,
    dataset_name: str,
    scene_names: list[str],
) -> str:
    """Builds the tabular of one metric on one dataset with one column per scene and the average."""
    return '\n'.join([
        f'\\begin{{tabular}}{{l{"c" * len(scene_names)}|c}}',
        '\\toprule',
        f'\\multicolumn{{{len(scene_names) + 2}}}{{c}}{{{format_metric_name(metric_name, higher_is_better)} on {escape_latex(dataset_name)}\\vspace{{2pt}}}}\\\\',
        'Method & ' + ' & '.join(f'\\textit{{{escape_latex(scene_name)}}}' for scene_name in scene_names) + ' & \\textit{Average} \\\\',
        '\\midrule',
        *build_rows(table, unranked),
        '\\bottomrule',
        '\\end{tabular}',
    ])


def build_latex_table(tabulars: list[str], dataset_name: str) -> str:
    """Builds a table stacking the per-metric tabulars of one dataset."""
    return '\n'.join([
        '\\begin{table*}[t]',
        '\\caption{',
        f'Per-scene image quality metrics on {escape_latex(dataset_name)}.',
        'The three best results are highlighted in \\textcolor{1stText}{\\textbf{green}} in descending order of saturation.',
        f'}}\\label{{tab:per_scene_results_{dataset_name}}}',
        '\\centering',
        '\\setlength\\tabcolsep{2pt}',
        '{\\scriptsize',
        '\n'.join(tabulars) + '%',  # no space after the last tabular, which would shift it off center
        '}',
        '\\end{table*}',
    ])


def build_latex_aggregated_table(
    table: list[list[str]],
    unranked: list[list[str]],
    metric_names: list[str],
    higher_is_better: list[bool],
    dataset_names: list[str],
) -> str:
    """Builds a table with the average of each metric on each dataset."""
    num_metrics = len(metric_names)
    escaped_dataset_names = [escape_latex(dataset_name) for dataset_name in dataset_names]
    dataset_list = ' and '.join(escaped_dataset_names) if len(dataset_names) <= 2 else ', '.join(escaped_dataset_names[:-1]) + f', and {escaped_dataset_names[-1]}'
    return '\n'.join([
        '\\begin{table*}[t]',
        '\\caption{',
        f'Quantitative results on {dataset_list}.',
        'The three best results are highlighted in \\textcolor{1stText}{\\textbf{green}} in descending order of saturation.',
        '}\\label{tab:results}',
        '\\centering',
        '\\setlength\\tabcolsep{2pt}',
        '\\scriptsize',
        f'\\begin{{tabular}}{{l{"c" * num_metrics * len(dataset_names)}}}',
        '\\toprule',
        ' & ' + ' & '.join(f'\\multicolumn{{{num_metrics}}}{{c}}{{{dataset_name}}}' for dataset_name in escaped_dataset_names) + ' \\\\',
        ' '.join(f'\\cmidrule(lr){{{2 + i * num_metrics}-{1 + (i + 1) * num_metrics}}}' for i in range(len(dataset_names))),
        'Method & ' + ' & '.join(
            format_metric_name(metric_name, metric_higher_is_better)
            for _ in dataset_names
            for metric_name, metric_higher_is_better in zip(metric_names, higher_is_better)
        ) + ' \\\\',
        '\\midrule',
        *build_rows(table, unranked),
        '\\bottomrule',
        '\\end{tabular}',
        '\\end{table*}',
    ])
