<img src="demo/logo.svg" width="76" height="76" alt="">

# Weekly demand at Olist

**[Try the live demo](https://srohitsuryaa21.github.io/supply-chain-forecasting/)**

In the week of 30 July, customers placed 2,048 orders. Three weeks later, they placed 1,059. The best forecast in this experiment still overshot that last week by **429 orders**.

[Open the notebook](notebooks/supply_chain_forecasting.ipynb) · [Dashboard source](dashboard/app.py) · [Interactive case study](https://rohitsuryaa.com/work/supply-chain-intelligence/)

![Weekly Olist orders and SARIMA forecasts from 2 July to 20 August 2018. The last forecast was 1,488 against 1,059 actual orders.](docs/weekly-orders.svg)

## What counts as demand?

The raw orders file has 99,441 rows. Joining from the items table leaves 112,650 line items across 98,666 distinct orders. I counted each order once per purchase week, even when it contained several products.

After trimming partial weeks and the early launch period, the series covers 86 weeks. I used the first 78 for training and held out the last eight, starting 2 July 2018. The chart uses the notebook’s saved predictions for those eight Mondays.

| Forecast | Mean absolute error, orders | Mean absolute percentage error |
|---|---:|---:|
| SARIMA (0,1,2) × (1,1,1) with a 26-week period | **248.46** | **18.50%** |
| Repeat the last week | 394.00 | 25.82% |
| Four-week average | 380.75 | 25.85% |
| Twelve-week average | 361.98 | 25.89% |
| XGBoost with lagged demand | 426.25 | 26.93% |
| Additive Holt-Winters | 497.09 | 30.55% |

SARIMA cut the average miss by about **146 orders a week** compared with repeating the last observation. I’d want to see the same advantage across several forecast dates before using it for purchasing. The XGBoost row also needs care. Its later lag features include observed orders from earlier test weeks, so it had more recent information than the fixed eight-week forecast.

## From orders to stock

The inventory exercise treats one order as one unit of demand. With two weeks of lead time and a 95% service target, the example gives a reorder point of **3,529 units**, including 1,245 units of safety stock. To use this for a particular product, I’d recalculate demand and lead time for that product.

The seller analysis returns to item-level rows. It scores sellers with at least 20 delivered rows using late frequency (50%), days late (30%) and delivery time (20%).

## Run the analysis

1. Download the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and extract all nine CSVs directly into `data/raw/`. Keep their original filenames.
2. From the repository root, run the commands below in a Python virtual environment.

```sh
python -m pip install -r requirements.txt
python -m jupyter lab notebooks/supply_chain_forecasting.ipynb
```

3. Run the notebook from top to bottom with `notebooks/` as its working directory. It writes `master_df.csv`, `weekly_demand.csv`, `inventory_parameters.csv` and `seller_risk_scores.csv` to `data/processed/`.
4. In a second terminal with the same environment, run `python dashboard/app.py` from the repository root. Open [localhost:8050](http://localhost:8050).

The dashboard refits SARIMA on the full series for a separate **12-week outlook**. The eight-week comparison above is the backtest.

Data credit · Olist, Brazilian E-Commerce Public Dataset, CC BY-NC-SA 4.0.
