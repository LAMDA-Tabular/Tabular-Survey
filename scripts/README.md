# Weekly paper updates

The workflow runs on Mondays at 09:17 in China (01:17 UTC) after it is merged into main. It searches arXiv for initial submissions over the previous 14 days. A one-week overlap helps catch delayed indexing. It checks arXiv IDs, normalized titles and available DOIs against the README and within each batch.

## Publishing and previews

1. A change to the workflow file or screening script on main triggers an automatic preview. To preview manually in Actions, select **Weekly tabular papers**, then **Run workflow** on main. Leave **Preview only** checked. Review the candidates and screening method in the run summary. A preview makes no commits.
2. For scheduled runs or a manual run with preview unchecked, the default mode commits up to 15 model-selected papers directly to main in a single README-only change. No changes means no commit. Missing credentials, invalid model output or a failed API request stop the run before publication.
3. Review relevance, category, venue, code links and method names. The script uses CoRR for preprints and leaves unverified code links blank. It inserts each paper into one of the five tables or seven extension lists. The initial submission year determines the table year.

Direct publishing requires that branch rules allow GitHub Actions to push to main. In optional review mode, the workflow pushes a separate branch and opens a pull request. An open weekly PR pauses further review PRs until it is merged or closed. If PR creation is disabled, the run summary links to the pushed branch for manual review. An administrator can check **Settings → Actions → General → Workflow permissions** and the organization's Actions policy.

## Screening options

- Only review mode or a local run can use title rules without a key. These rules can miss or misclassify papers.
- Set the Actions secret `TABULAR_OPENAI_API_KEY` to enable model screening. Each run, including a preview, can send up to 60 public arXiv IDs, titles and abstract excerpts to OpenAI in batches of 10. API charges apply. The default model is `gpt-5.4-mini`. The optional variable `PAPER_MODEL` selects a Chat Completions model supporting strict structured outputs. The model only selects IDs and categories. The script builds links from arXiv metadata.
- The default `PAPER_MODE` is `direct`. Set the repository variable `PAPER_MODE` to `pr` to require review. Delete the variable to return to automatic publication. To pause all scheduled updates, disable the workflow in Actions.

## Local checks

Run from the repository root with Python 3.10 or later. The first two commands run offline. The last command previews live results, using model screening if `OPENAI_API_KEY` is present in the local environment. Add `--write` to update the local README.

```sh
python3 -m unittest discover -s scripts -p test_weekly_papers.py
python3 scripts/weekly_papers.py --check
python3 scripts/weekly_papers.py
```
