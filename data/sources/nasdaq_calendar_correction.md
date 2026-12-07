# Nasdaq-100 source calendar correction

The first replay stopped at feature eligibility, before any score was computed. The FRED response contained an observation of 7,689.715 on 19 April 2019, within 0.005 points of the 18 April close of 7,689.720. VXN has no observation on that date. The U.S. equities market was closed for Good Friday, so the script drops the non-session observation before calculating returns or ranks. This leaves the frozen model settings, dates, comparators and scoring plan in place. The original protocol receipt identifies the pre-download script, and the second receipt records the scoring script with the documented calendar correction.

[Contemporaneous SEC filing with the 2019 U.S. securities-market holidays](https://www.sec.gov/Archives/edgar/data/1616668/000089418918006393/pacer-ft_485a.htm)
