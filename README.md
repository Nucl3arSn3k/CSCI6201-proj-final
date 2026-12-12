# The Smell of Shaw: correlation of sanitation-type complaints in Shaw with bar locations

## Team member names
Kestor Brown

## Selected datasets
The datasets are both provided by the City of DC via DC Open Data: the *311 City Service Requests in 2025* dataset and the *Alcohol License Business Locations* dataset.

- 311 City Service Requests in 2025: https://opendata.dc.gov/datasets/85a2474b468b4dfeb84f9165210fe5a3_18/about
- Alcohol License Business Locations (ABCA): https://opendata.dc.gov/datasets/cabe9dcef0b344518c7fae1a3def7de1/about (CC BY 4.0)

The 311 dataset is a .csv of non-emergency service calls made to DC's 311 line in 2025, while the Alcohol License Business Locations provides the location and type of business holding an alcohol license.

For the alcohol dataset, I excluded 7 categories because they are not bars and would not generate the same type of generalized disorder that I would be able to see reflected in the 311 dataset: Third-Party Delivery, Caterer, Internet, Wholesaler, Manufacturer, Marine Vessel and Railroad.

Both sets are cleaned first, namely keeping active license holders only in the alcohol license dataset, and dropping requests without coordinates from the sanitation dataset. Then I join the two datasets via the locations provided in each dataset and integrate them into one cell.

## Problem family
Regression

I split the city into individual grid squares of 0.003°, which gives a grid of 1,758 cells; 454 of them contain at least one license. I filter down to a category of incidents defined as "smell" related from the 311 list: Trash Collection Missed, Illegal Dumping, Sanitation Enforcement, Dead Animal Collection, Alley Cleaning, Street Cleaning, Rat Replacement Containers and Public Space Litter Can-Collection.

Smell-type request count is the target, while features are (non-sanitation) request count, bar licenses in the cell and licenses in surrounding cells.

I utilized two linear regressions: the first using the count of non-smell type requests, the second utilizing the two alcohol license counts on top of non-smell type requests. The individual regressions are also compared to a baseline. For the city-wide test, I run a classic 80/20 train/test split. As for Shaw specifically, I train on the 1,743 cells excluded from the bounds of Shaw, then test on the 15 Shaw cells. I used the scikit-learn library.

## Proposed research questions
1. Are sanitation-type complaints in Shaw spatially associated with bar locations?
2. Can bar density and other local features predict how many complaints the area receives?

## Progress
Project is feature complete

Using an 80/20 test split citywide, I attempt to find the correlation between alcohol licenses and sanitation-type 311 complaints. I look into sanitation-type 311 complaints in the Shaw neighborhood specifically as well, training on all other parts of the city and testing on Shaw. I found that volume predicts sanitation-related 311 request volume elsewhere, but bars add very little in terms of accuracy. The correlation is weak between alcohol licenses and 311 complaints and has confounding effects with request density.

In respect to my first question Shaw is inconclusive. From what I can see, the association between alcohol licenses and 311 type complaints is mostly a function of density.

In respect to my second question, the answer is yes for citywide cases, via overall request volume.

## Figures
- `figures/04_bars_and_complaints_map_dc.png`: Smell-type 311 requests per cell with alcohol licenses overlaid. This is a heatmap of smell type requests with the color of the affected cells varying from very light blue for a minimal amount of requests, to a very dark blue for a higher amount of requests. The alcohol license holding locations are displayed as orange dots on the map, with a bounding box around the Shaw area.
- `figures/04_bars_and_complaints_map_shaw.png`: Shaw's 15 cells with locations of license-holders overlaid. This is a close-up look at the 15 cells that make up Shaw.
- `figures/06_decile_check.png`: Licensed and unlicensed cells. A dot plot with error bars to help split bars from overall levels of activity in the individual grid squares. Cells were grouped into 10 bands based on request volume. The bottom panel is a line graph showing that licensed cells are not busier than unlicensed cells within the same band of activity.

## Install and run instructions
Clone the repo, make sure you have the required libraries (pandas, matplotlib and scikit-learn),as well as a Python version 3.10 or newer. Then run the following from project root:

    python src/analysis.py

## Next steps for final project
- **What is working:** The answer is yes for citywide cases via overall request volume: adding overall request volume cuts the MAE from 40.31 to 27.85.
- **Limitations:** Density has confounding factors with regard to bars, so any excess activity caused by the bars can't be cleanly separated from high foot traffic. A license count is a bad proxy for actual bar activity. The main predictor is (non-sanitation) 311 data as well. Shaw is small, at only 15 cells.
- **Next steps:** Drill down into the 311 complaints and filter by times, for example common busy hours for bars on St. Patrick's Day, to see if the complaints spike around then in a district like Shaw. I could also look at different bar districts in DC.

## AI use
Claude AI was used to assist with writing the code and generation of data visualizations.
