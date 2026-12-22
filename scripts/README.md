# Weekly paper updates

The workflow runs on Mondays at 09:17 in China (01:17 UTC) after it is merged into main. It searches arXiv for initial submissions over the previous 14 days. A one-week overlap helps catch delayed indexing. It checks arXiv IDs, normalized titles and available DOIs against the README and within each batch.

## Preview and review

1. In Actions, select **Weekly tabular papers**, then **Run workflow** on main. Leave **Preview only** checked. Review the candidates and screening method in the run summary. A preview makes no commits.
2. For scheduled runs or a manual run with preview unchecked, the default mode creates one review PR for up to 15 new papers. No changes means no commit. An open weekly PR pauses further publishing. Merge or close it before running again. Unmerged entries can reappear within the search window.
3. Review relevance, category, venue, code links and method names. The script uses CoRR for preprints and leaves unverified code links blank. It inserts each paper into one of the five tables or seven extension lists. The initial submission year determines the table year.

The repository must allow GitHub Actions to push a branch and create pull requests. If PR creation is disabled, the run summary links to the pushed branch for manual review. An administrator can check **Settings → Actions → General → Workflow permissions** and the organization's Actions policy.

## Screening options

- Without a key, the workflow uses title rules. These can miss or misclassify papers.
- Set the Actions secret `TABULAR_OPENAI_API_KEY` to enable model screening. Each run, including a preview, can send up to 60 public arXiv IDs, titles and abstract excerpts to OpenAI in batches of 10. API charges apply. The default model is `gpt-5.4-mini`. The optional variable `PAPER_MODEL` selects a Chat Completions model supporting JSON mode. The model only selects IDs and categories. The script builds links from arXiv metadata.
- The default `PAPER_MODE` is `pr`. Only set this repository variable to `direct` if maintainers want unattended pushes to main and branch rules permit them. Direct mode requires a model key. To restore review, delete the variable or set it to `pr`. To pause all scheduled updates, disable the workflow in Actions.

## Local checks

Run from the repository root with Python 3.10 or later. The first two commands run offline. The last command previews live results, using model screening if `OPENAI_API_KEY` is present in the local environment. Add `--write` to update the local README.

```sh
python3 -m unittest discover -s scripts -p test_weekly_papers.py
python3 scripts/weekly_papers.py --check
python3 scripts/weekly_papers.py
```
