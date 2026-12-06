```
 ___       _       _ _ _                  _     _____              _ _               ____        _ 
|_ _|_ __ | |_ ___| | (_) __ _  ___ _ __ | |_  |_   _| __ __ _  __| (_)_ __   __ _  | __ )  ___ | |_
 | || '_ \| __/ _ \ | | |/ _` |/ _ \ '_ \| __|   | || '__/ _` |/ _` | | '_ \ / _` | |  _ \ / _ \| __|
 | || | | | ||  __/ | | | (_| |  __/ | | | |_    | || | | (_| | (_| | | | | | (_| | | |_) | (_) | |_ 
|___|_| |_|\__\___|_|_|_|\__, |\___|_| |_|\__|   |_||_|  \__,_|\__,_|_|_| |_|\__, | |____/ \___/ \__|
                         |___/                                               |___/                   
₿   Ξ   ₳   ₮   ✕   ◎   ●   Ð   Ł   Ƀ   Ⱥ   ∞   ξ   ◈   ꜩ   ɱ   ε   ɨ   Ɓ   Μ   Đ  ⓩ  Ο   Ӿ   Ɍ  ȿ
```

[![License: MIT](https://img.shields.io/badge/License-MIT-brightgreen.svg)](https://github.com/asavinov/prosto/blob/master/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/intelligent-trading-bot)](https://pypi.python.org/pypi/intelligent-trading-bot)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/intelligent-trading-bot)](https://github.com/asavinov/intelligent-trading-bot)
[![Tests](https://github.com/asavinov/intelligent-trading-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/asavinov/intelligent-trading-bot/actions/workflows/tests.yml)
[![Docs](https://github.com/asavinov/intelligent-trading-bot/actions/workflows/docs.yml/badge.svg)](https://github.com/asavinov/intelligent-trading-bot/actions/workflows/docs.yml)
[![Documentation](https://img.shields.io/badge/docs-latest-blue)](https://asavinov.github.io/intelligent-trading-bot/)

[**DOCUMENTATION**](https://asavinov.github.io/intelligent-trading-bot/)

> [![https://t.me/intelligent_trading_signals](https://img.shields.io/badge/Telegram-2CA5E0?logo=telegram&style=for-the-badge&logoColor=white)](https://t.me/intelligent_trading_signals) 📈 **<span style="font-size:1.5em;">[Intelligent Trading Signals](https://t.me/intelligent_trading_signals)</span>** 📉 **<https://t.me/intelligent_trading_signals>**

# Intelligent trading bot

The aim of the project is to develop a generic forecasting framework that combines machine learning (ML) and feature engineering (FE). It can be applied to almost any kind of time-series and domain including crypto-currencies, classical stock markets, trading futures, energy markets and so on. It is important only that enough historic data is available to train ML models (like ARIMA or neural networks) and domain-knowledge is encoded in custom features using feature engineering (similar to moving averages but taking into account specifics of the problem domain). 

The project provides the following major functionalities:

- Principled separation between *two modes*: *Offline* (or batch) and *Online* (or stream). The challange is to avoid duplication of artifacts by defining the elements only one time and, on the other hand, ensuring the correct and consistent behavior when switching the modes.

    - *Offline* mode is intended for automatically extracting knowledge from historic data, particularly for training ML models or determining statistical parameters

    - *Online* mode is intended for making forecasts based on the knowledge (models) extracted from historic data as well as (expert) knowledge encoded in domain-specific features via feature engineering

- *Extensible design* that provides an easy way to define and use *derived features* via (Python) functions. This includes both standard technical indicators and arbitrary [custom features](https://asavinov.github.io/intelligent-trading-bot/features). Features can be encoded and parameterized by both expert domain-specific knowledge and knowledge extracted from historic data. The feature-engineering layer relies on the [column-oriented approach](https://asavinov.github.io/intelligent-trading-bot/column-oriented-design), where new features are defined in terms of previously defined features, so that all features form a directed acyclic graph (DAG) of definitions

- Support for different *trade frequencies* (time rasters or sample rates). For example, it is possible to develop a trading bot for 1 minute analysis, 1 hour analysis, or daily analysis.

- Integration with the external environment through input and output adapters:
    - *Input* data is provided via custom data collectors that fetch data from an external data source in online mode or download historic data in offline mode
    - *Output* results are sent to consumers via custom functions that send forecasts (such as signals or predictions in online mode) to external consumers, for example Telegram channels, API endpoints, databases, or systems that execute real transactions

- [Scripts](https://asavinov.github.io/intelligent-trading-bot/scripts) for *backtesting* and measuring trade performance on historic data. In particular, walk-forward prediction can be performed by regularly re-training ML models and hence changing the behavior of the system.

- A *[trading service](https://asavinov.github.io/intelligent-trading-bot/server)* for online mode that uses a [configuration file](https://asavinov.github.io/intelligent-trading-bot/configuration) to regularly retrieve data updates, perform analysis, and send signals or execute trade transactions

# Offline mode

The diagram below shows the main steps executed in offline (batch) mode by the corresponding scripts. The main purpose of this data processing pipeline is to train (forecasting) machine learning models by assuming that the features consumed by a model, features produced by a model as well as labels used to train them are custom features. 

![Batch data processing pipeline](docs/images/fig_1.png)

All scripts implementing these steps run in batch mode by loading some input data and storing some output files. These batch scripts are located in the `itb.scripts` package. To execute all the steps these scripts should be run as the following sequence:

* `python -m itb.scripts.download -c config.json`
* `python -m itb.scripts.merge -c config.json`
* `python -m itb.scripts.features -c config.json`
* `python -m itb.scripts.labels -c config.json`
* `python -m itb.scripts.train -c config.json`
* `python -m itb.scripts.predict -c config.json`
* `python -m itb.scripts.signals -c config.json`
* `python -m itb.scripts.output -c config.json`

All necessary parameters are provided in the configuration file. Some sample configuration files can be found in the `configs` folder. Here are some common parameters of the configuration file:
* `data_folder` - location of data files which are needed only for batch offline mode
* `symbol` it is a trading pair like `BTCUSDT`
* `freq` data frequency according to `pandas` conventions

More details about the configuration can be found in the [documentation](https://asavinov.github.io/intelligent-trading-bot/configuration).

Here are main steps of the batch data processing pipeline: 

- **Download data.** This batch script will download historic data from one or more data sources and store them in separate files. The data sources are listed in the `data_sources` section. One entry in this list specifies a data source as well as `column_prefix` used to distinguish columns with the same name from different sources.

- **Merge source data.** The downloaded data are stored in multiple files. The system however works with only one data table therefore all these data rows (typically candle lines) must be merged into one table. This is done by the `merge` script. It aligns all data entries according to their time stamp, that is, one record in the output file will merge records with the same time stamp from all input files. In addition, it will produce continuous raster in case there are gaps in the input files.  

- **Generate features.** This script is intended for computing derived features. The features will be added as additional columns to the main data table. Feature definitions are provided in the `feature_sets` section of the configuration file. Each entry in this list specifies a *feature generator* as well as its parameters. The script loads one merged input file, applies feature generation procedures and stores all derived features in an output file. 
  * Not all generated features must be used for training and prediction. Some of them can be used as input to next features. Other feature could be used only for the feature selection process where we want to find which of them have better predictive power. For the train/predict phases, a separate explicit list of features is specified 
  * Currently it runs in non-incremental mode by computing features for *all* available input records (and not only for the latest update), and hence it may take significant time for complex configurations. Yet, in online (stream) mode, features can be computed more efficiently if it is supported by the feature generator
  * Feature generation functions get additional parameters like windows from its config section
  * The same features must be used in online (stream) mode (in the service when they are applied to a micro-batch) and offline mode. This is guaranteed by design

- **Generate labels.** This script is similar to feature generation because it adds new columns to the input file. However, these columns describe something that we want to predict and what is not known when running in online mode. In other words, features are computed from previous (historic) data while labels are computed from future data. For example, a label could find maximum price increase during next hour. Computationally it is the same as defining features but this step is separate because we do not need (and cannot compute) this in online mode. This script will apply all labels defined in the `label_sets` section, add them as new columns and store the result in the output file. Just like for features, not all labels must be really used -- they could be generated for exploratory purposes. The really used labels are listed in the `labels` section.

- **Train prediction models.** The purpose of this step is to analyze historic data and produce ML models as output files. These ML models store in a condensed form some knowledge about the time series and they are used then in online (stream) mode for forecasting. More specifically, one ML model is trained to predict some label based on the generated features. When this model is applied to the latest data in online mode, it will predict the value of this label which is normally used to make some trade decision. The parameters for the train script are specified in the `train_feature_sets` section. Currently classification and regression algorithms can be used. They can automatically scale input features if specified in the configuration. The trained models are applied to the train data set and the prediction scores are stored in this file `prediction-metrics.txt`.

- **Post-processing.** After ML models were applied and some predictions were generated as new columns, we might want to compute something else based on these predictions. It is very similar to normal feature generation with the difference that it is done after predictions. For example, we could aggregate the predictions generated by ML algorithms for different labels and produce one *intelligent indicator* which is supposed to be used for making trade decisions. These computations are performed according to parameters in the `signal_sets` section which has same structure as feature generators. The result is one or more new columns.

- **Output signal generation and output adapters.** Each previous step adds new columns to the data table with historic (in batch mode) or latest (in stream mode) data table. Yet, we need to provide some functions for interacting with external systems, for example, sending messages, storing signals in the database or executing real transactions (buying or selling some assets). How it is done is configured in the `output_sets`. Each entry in this list specifies a function which is supposed to do some interaction with an external system. For example, the generator `score_notification_model` will send a message to the configured Telegram channel.

# Backtesting

When training ML models we need to find the best hyper-parameters. This is done in some traditional ways and is not explicitly supported by this framework. Yet, even if we find good hyper-parameters this does not guarantee that our trade performance will be good. The ultimate criterion for choosing among various features, labels, ML algorithms and their hyper-parameters is trade performance. Computing real (or close to real) trade performance is supported by the following two scripts working with historic data and helping to estimate trade performance of the whole pipeline. 

The `predict_rolling` script applies prediction to some data (similar to the `predict` script) but does it by regularly re-training ML models. This makes the predictions much more realistic because the models are applied to unseen data only (data which is was not used for training) but the models are regularly re-trained after enough new data was collected. It is precisely what is done in real system but this script applies this to historic data. The scripts implements rolling walk-forward splits by training the models for each using previous data and applying them for predicting the next predict interval.

The `simulate` script applies some (pre-defined) logic of trading to historic data which includes all data expected in online mode. Essentially, it scans the historic data by applying the trade rules and produces buy-sell transactions which are then aggregated.

# Online service

This script starts a service: `python -m service.server -c config.json`

The service will periodically (for example, every minute) execute these tasks:
* Retrieve the latest data from the server and update the current data window which includes some history (the history length is defined by a configuration parameter)
* Compute derived features based on the nearest history collected (which now includes the latest data). The features to be computed are described in the configuration file and are exactly the same as used in batch mode during model training
* Apply several (previously trained) ML models by predicting values of the labels which are also treated as (more complex) derived features. Trained models are loaded from the `MODELS` folder specified in the configuration file
* Aggregate the results of forecasting produced by different ML models and compute the final signal score which reflects the strength of the upward or downward trend. Here we use many previously computed scores as inputs and derive one output score. 
* Execute functions for interacting with external systems, for example, by sending notifications to a Telegram channel. It is also possible to configure a real trader which will execute buy or sell transactions

# Intelligent trading signals

It is a cloud signaling service demonstrating how this project can be used. It regulary sends its signals to this Telegram channel:

📈 **[Intelligent Trading Signals](https://t.me/intelligent_trading_signals)** 📉 **<https://t.me/intelligent_trading_signals>**

Everybody can subscribe to the channel to get the impression about how this project can be used. The configuration(s) may change but normally they send an intelligent indicator between -1 and +1. Positive values are interpreted as future growth and nagative values indicate that the price is likely to fall. 

Example notification: 

> ₿ 24.518 📉📉📉 Score: -0.26

If the intelligent indicator exceeds some threshold specified in the model then buy or sell signal is generated:

> 〉〉〉📈 ₿ 74,896 Indicator: +0.12 ↑ BUY ZONE 1min

Here three arrows mean buy signal for bitcoin at the current price 74,896 and the indicator value 0.12. `1min` frequence (analysis every minute). Such messages can be customized using Python functions including diagrams.  
