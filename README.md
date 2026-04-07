# Hull Tactical Market Prediction 


## Data Architecture

### Training Data Structure

**train.csv** contains decades of historical market data with:
- **date_id**: Unique identifier for each trading day
- **Feature Categories**:
  - **M*** (Market Dynamics/Technical): Price movements, volume, technical indicators
  - **E*** (Macro Economic): GDP, unemployment, inflation metrics
  - **I*** (Interest Rates): Federal funds rate, yield curves, credit spreads
  - **P*** (Price/Valuation): P/E ratios, book values, valuation multiples
  - **V*** (Volatility): VIX, realized volatility, implied volatility measures
  - **S*** (Sentiment): Investor sentiment, positioning, flow data
  - **MOM*** (Momentum): Price momentum, relative strength indicators
  - **D*** (Dummy/Binary): Categorical flags, regime indicators

**Target Variables** (Training Only):
- **forward_returns**: Raw next-day returns
- **risk_free_rate**: Federal funds rate for risk-free benchmark
- **market_forward_excess_returns**: Target variable (winsorized excess returns)

### Test Data Structure

**test.csv** provided through evaluation API:
- Same feature columns as training data
- **is_scored**: Boolean indicating if row counts toward evaluation
- **Lagged Variables** (1-day lag to prevent lookahead):
  - lagged_forward_returns
  - lagged_risk_free_rate
  - lagged_market_forward_excess_returns

### Data Quality Considerations

**Missing Values**:
- Extensive missing values in early historical data
- Features have different inception dates
- More recent data (last 5-10 years) generally complete

**Data Characteristics**:
- Non-stationary time series (regime changes)
- Heteroskedastic (time-varying volatility)
- Fat-tailed distributions (market crashes/surges)
- Autocorrelation in features and returns
- Regime-dependent relationships

---

## Solution Architecture

### High-Level Design

The solution follows a multi-stage pipeline:

1. **Data Ingestion** → Load and validate training data
2. **Feature Engineering** → Create 100+ derived features
3. **Feature Selection** → Identify predictive signals
4. **Model Training** → Ensemble of complementary algorithms
5. **Validation** → Walk-forward testing
6. **Allocation Optimization** → Convert predictions to positions
7. **Submission** → Real-time prediction via API

### Design Philosophy

**Robustness Over Complexity**:
- Simple, interpretable models preferred
- Conservative allocation strategies
- Focus on regime-aware predictions

**Risk-First Approach**:
- Volatility management integrated into allocation
- Drawdown protection mechanisms
- Conservative leverage usage

**Production-Ready**:
- Handles missing data gracefully
- Fast inference (<9 hours for full test set)
- No external data dependencies
- Stable across market conditions

---

## Feature Engineering Strategy

### Feature Categories Created

#### Rolling Statistics
**Purpose**: Capture trend and mean-reversion patterns

**Time Windows**: 5-day (weekly), 20-day (monthly), 60-day (quarterly)

**For Each Feature Group**:
- Rolling mean: Trend direction
- Rolling standard deviation: Volatility regime
- Applied to market, economic, volatility, sentiment groups

**Rationale**: Different signals operate on different timeframes. Short-term momentum vs. long-term mean reversion.

#### Lag Features
**Purpose**: Create history-aware features while respecting time

**Lag Periods**: 1-day, 5-day, 20-day

**For Each Feature Group**:
- Direct lag: Value from N days ago
- Change: Difference from N days ago
- Applied to all non-dummy feature groups

**Rationale**: Markets often react with delays. Yesterday's news becomes today's price action.

#### Volatility Regime Indicators
**Purpose**: Identify high vs. low volatility periods

**Components**:
- 20-day realized volatility (short-term)
- 60-day realized volatility (long-term)
- High volatility regime flag (20d vol > 75th percentile)

**Rationale**: Different strategies work in different volatility regimes. High vol = more mean reversion, low vol = more momentum.

#### Cross-Group Interactions
**Purpose**: Capture non-linear relationships between feature categories

**Key Interactions**:
- Volatility × Sentiment: Fear gauge combined with positioning
- Market × Momentum: Trend strength combined with technical signals

**Rationale**: Features don't operate in isolation. High volatility + negative sentiment = different signal than high volatility + positive sentiment.

#### Market State Features
**Purpose**: Identify structural market conditions

**Components**:
- Cumulative returns: Overall trend
- Drawdown: Distance from recent peak
- In-drawdown flag: Recovery indicator

**Rationale**: Markets behave differently in drawdowns vs. new highs. Recovery patterns differ from continuation patterns.

### Feature Engineering Principles

**Temporal Integrity**:
- Never use future information
- All features computable at prediction time
- Respect lag structure in test data

**Robustness**:
- Handle missing values gracefully
- Use minimum periods for rolling calculations
- Fill unknowns conservatively (median, zero, carry-forward)

**Dimensionality Management**:
- Start with ~100-150 features
- Let ensemble models handle feature selection
- Monitor for multicollinearity

---

## Model Design

### Ensemble Architecture

**Model Components**:
1. **Ridge Regression** (Linear baseline)
2. **LightGBM** (Gradient boosting)
3. **Random Forest** (Tree ensemble - optional)

### Model Rationale

#### Ridge Regression
**Purpose**: Linear baseline, fast inference, interpretable

**Advantages**:
- Captures linear relationships
- L2 regularization prevents overfitting
- Fast training and prediction
- Stable across market regimes

**Hyperparameters**:
- Alpha = 1.0: Moderate regularization

####  LightGBM
**Purpose**: Non-linear pattern detection

**Advantages**:
- Captures complex interactions
- Handles missing values natively
- Feature importance metrics
- Regularization prevents overfitting

**Hyperparameters**:
- n_estimators = 100-200: Prevent overfitting
- learning_rate = 0.05: Slow, stable learning
- max_depth = 4-5: Limit tree complexity
- min_child_samples = 100: Require statistical significance
- subsample = 0.8: Random sampling for robustness
- colsample_bytree = 0.8: Feature randomness

**Configuration Rationale**: Conservative settings prioritize generalization over training fit.

####  Random Forest (Optional)
**Purpose**: Diverse tree ensemble

**Advantages**:
- Different from LightGBM (bagging vs. boosting)
- Robust to outliers
- Natural feature selection

**Hyperparameters**:
- n_estimators = 100: Balance speed and accuracy
- max_depth = 8: Moderate tree depth
- min_samples_split/leaf = 100/50: Prevent overfitting

### 6.3 Ensemble Strategy

**Prediction Combination**:
- Equal weighting: 33% Ridge, 33% LightGBM, 33% Random Forest
- Or simplified: 50% Ridge, 50% LightGBM for faster inference

**Rationale**:
- Ridge captures linear trends
- LightGBM captures non-linear patterns
- Averaging reduces variance
- No single model dominates

**Alternative Weighting**:
Could optimize weights using validation set, but equal weighting:
- Simpler
- Less prone to overfitting validation set
- More robust out-of-sample

### 6.4 Training Strategy

**Data Selection**:
- Use recent data (last 500-1000 trading days)
- Approximately 2-4 years
- Balances data quantity with relevance

**Rationale**:
- Market structure changes over time
- Recent data more relevant than 20-year-old data
- Avoids overfitting to obsolete patterns
- Faster training

**Data Preprocessing**:
1. Fill missing values with median (training) or zero (test)
2. Robust scaling (median and IQR)
3. No outlier removal (market extremes are real)

---

##  Allocation Strategy

### Conversion Logic

**Input**: Predicted excess return (e.g., 0.0005 = 0.05%)

**Output**: Portfolio allocation (0.0 to 2.0)

### Allocation Rules

**Strong Positive Signal** (return > 0.1%):
- Allocation: 1.3x (130% exposure)
- Rationale: High conviction long

**Weak Positive Signal** (return > 0.03%):
- Allocation: 1.1x (110% exposure)
- Rationale: Modest overweight

**Neutral Signal** (-0.03% to 0.03%):
- Allocation: 1.0x (100% exposure)
- Rationale: Stay invested (market bias positive over time)

**Weak Negative Signal** (return < -0.03%):
- Allocation: 0.8x (80% exposure)
- Rationale: Modest underweight

**Strong Negative Signal** (return < -0.1%):
- Allocation: 0.5x (50% exposure)
- Rationale: Defensive positioning

### Allocation Philosophy

**Conservative by Design**:
- Never fully exit (minimum 50%)
- Limited leverage (maximum 130%)
- Gradual position changes

**Rationale**:
- Markets have upward bias long-term
- Transaction costs favor fewer trades
- Whipsaw protection
- Volatility constraint management

**Risk Management**:
- Hard caps at 0% and 200%
- No extreme leverage
- Bias toward staying invested



## Validation Framework

### Walk-Forward Validation

**Methodology**: Time Series Cross-Validation

**Process**:
1. Split data into 5 sequential folds
2. Train on earlier data
3. Test on later data
4. Never test on past data (no lookahead)
5. Repeat for all folds

**Example**:
- Fold 1: Train on years 1-2, test on year 3
- Fold 2: Train on years 1-3, test on year 4
- Fold 3: Train on years 1-4, test on year 5
- Etc.

### Validation Metrics

**Mean Absolute Error (MAE)**:
- Average prediction error magnitude
- Lower is better
- Interpretable in return units

**Root Mean Square Error (RMSE)**:
- Penalizes large errors more heavily
- Lower is better
- Standard regression metric

**Correlation**:
- Pearson correlation between predicted and actual
- Range: -1 to +1
- Measures linear relationship strength

**Direction Accuracy**:
- Percentage of correctly predicted directions (up/down)
- Range: 0% to 100%
- Key metric for trading strategies

### Production Simulation

**Realistic Testing**:
- Simulate day-by-day predictions
- No batch processing
- Handle missing data as it would appear
- Test allocation strategy

**Performance Tracking**:
- Cumulative returns
- Volatility vs. benchmark
- Maximum drawdown
- Sharpe ratio approximation

---

## Implementation Details

### Data Flow

**Training Phase**:
1. Load train.csv (all historical data)
2. Engineer features
3. Filter to recent data (last 1000 days)
4. Remove rows with missing targets
5. Split features and target
6. Train ensemble
7. Validate using walk-forward

**Prediction Phase**:
1. Receive test batch from API
2. Engineer same features
3. Ensure feature alignment
4. Fill missing values
5. Scale using training scaler
6. Predict returns
7. Convert to allocations
8. Submit via API

### API Integration

**Kaggle Evaluation API**:
- Provides test data in batches
- Enforces no lookahead
- Tracks submission status
- Validates allocation constraints


