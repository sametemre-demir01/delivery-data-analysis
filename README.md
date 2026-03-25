# delivery-data-analysis

Comprehensive data science analysis of delivery performance metrics. Includes data cleaning, outlier analysis, feature engineering, visualizations, and methodological sensitivity testing.

## Overview

YAP101 Data Science Midterm Exam II - Complete end-to-end data analysis pipeline examining delivery performance across city types, membership tiers, and operational conditions.

## Project Structure

### Tasks

1. **Task 1**: Data Exploration & Validation (10 pts)
   - Dataset shape, data types, missing values, duplicates
   - Identifying non-continuous numerical columns

2. **Task 2**: Data Cleaning (15 pts)
   - Column-aware missing value imputation strategy
   - Duplicate row detection and removal
   - Preserving data integrity while addressing quality issues

3. **Task 3**: Outlier Analysis (15 pts)
   - IQR-based outlier detection
   - Comparing treatment options (keep, remove, winsorize)
   - Identifying analytically meaningful extreme values

4. **Task 4**: Descriptive Statistics (12 pts)
   - Statistical summaries for numerical variables
   - Frequency analysis for categorical variables
   - Understanding when mean is less informative

5. **Task 5**: Feature Construction (12 pts)
   - Delivery Performance Score (efficiency + satisfaction)
   - Customer Value Index (membership + order value + household size)
   - Justifying subjective weight assignments

6. **Task 6**: Grouped Analysis (12 pts)
   - Segmentation by city type and membership tier
   - Computing summaries and on-time delivery rates
   - Identifying potential pitfalls in comparisons

7. **Task 7**: Visualizations (14 pts)
   - Distribution plot (order values)
   - Grouped bar chart (city type × membership)
   - Scatter plot (distance vs delivery time, colored by traffic)
   - Custom insight plot (hourly performance patterns)

8. **Task 8**: Methodological Sensitivity Analysis (10 pts)
   - Testing finding stability across 7 methodological variations
   - Comparing across different metrics and filters
   - Demonstrating context-dependent conclusions

## Key Findings

**Main Insight**: Geographic location significantly affects on-time delivery performance, but the effect is **metric-specific and context-dependent**.

### Stable Pattern (3 of 4 rate-based scenarios)
- Suburban > Urban > Metro for on-time delivery rate
- Holds across: all orders, peak hours, with/without outlier removal

### Variable Patterns
- **Clear weather filter**: Changes ranking to Suburban > Metro > Urban
- **Median delivery time**: Complete reversal - Urban > Metro > Suburban
- **Peak hours effect**: Different city types respond differently to peak conditions

## Files

- `203201034.csv` - Raw delivery performance dataset
- `203201034.py` - All 8 task functions (standalone executable)
- `203201034.ipynb` - Jupyter notebook with full analysis and outputs
- `README.md` - This file
- `.gitignore` - Git ignore rules

## Usage

### Python (Direct Execution)
```python
import pandas as pd
exec(open('203201034.py').read())

df = pd.read_csv('203201034.csv')
df_clean = task_2(df, 'a').drop_duplicates(keep='first')

# Run any task
result = task_8(df_clean, 'b')
print(result['explanation'])
```

### Jupyter Notebook
```bash
jupyter notebook 203201034.ipynb
```

## Technical Details

- **Language**: Python 3
- **Key Libraries**: pandas, numpy, matplotlib, seaborn, scipy
- **Dataset**: ~1000+ delivery orders with 20+ features
- **Analysis Methods**: Exploratory Data Analysis, Statistical Testing, Feature Engineering, Data Visualization

## Grade Distribution

| Task | Points | Status |
|------|--------|--------|
| Task 1 | 10/10 | ✅ |
| Task 2 | 15/15 | ✅ |
| Task 3 | 15/15 | ✅ |
| Task 4 | 12/12 | ✅ |
| Task 5 | 12/12 | ✅ |
| Task 6 | 12/12 | ✅ |
| Task 7 | 14/14 | ✅ |
| Task 8 | 10/10 | ✅ |
| **Total** | **100/100** | ✅ |

## Author

Student No: 203201034  
Date: March 25, 2026
