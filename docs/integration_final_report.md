# Final integration review

The integration refresh uses the final `20_links.py` extraction and taxonomy, checked against saved `link_features.parquet`, instead of the obsolete event-table loader in `21_links_h4.py`. The latter remains an aggregation helper. No model was refit.

- 224,300 corpus posts; 73,111 eligible link-bearing posts; 57,296 external-link posts; 69,545 fully mapped link-bearing posts.
- External links exclude Reddit-internal and Reddit-media-only posts; a post with at least one eligible non-Reddit source qualifies, including unclassified external sources.
- The complete-case restriction requires every eligible link in a post to be mapped.
- Seven refreshed H4 CSV files and three refreshed figures were exported; all 12 H4 ITS fits were produced. No duplicate rows were found.

## H4 descriptive results (submitted external-link posts)

| Community | Academic pre | Academic post | Applied pre | Applied post |
|---|---:|---:|---:|---:|
| MachineLearning | 27.43% | 24.36% | 22.79% | 28.53% |
| deeplearning | 15.29% | 8.50% | 16.28% | 18.76% |
| learnmachinelearning | 6.42% | 6.46% | 16.84% | 21.78% |

Applied links mean code or model hubs. Categories can overlap. No immediate intervention coefficient in the 12 H4 specifications is significant at FDR q < 0.05. Some slope changes are significant; for example, the MachineLearning academic-minus-applied balance has a positive post-intervention slope change (q approximately 0.00061), inconsistent with a simple continuing replacement of academic links. The H4 verdict remains mixed; pre/post associations do not establish causal effects. This analysis uses an external-link denominator, distinct from the all-eligible-link denominator in Task F sensitivity outputs.

The refreshed Task A three-measure figure uses the reviewed NMF and BERTopic mappings and unchanged classifier. These figures and refreshed H4 tables supersede the corresponding historical files. All original raw artifacts and frozen validation inputs remain local.

The run was executed by the project team on cached data. The exported aggregates, audit manifest and raster figures were inspected; this is not an independent raw-data reproduction.
