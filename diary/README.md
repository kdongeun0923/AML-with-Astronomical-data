# Research diary: Applied Machine Learning with Astronomical Data

## Week 2

### Research question

Using only SDSS DR16 photometric information (magnitudes in 5 filters, colors, a point·extended indicator), how well can machine learning (1) classify stars·galaxies·quasars and (2) estimate galaxy redshift, and where and why does it fail?

**Why this question:** In SDSS, both an object's type (class) and its redshift come from spectroscopy (the spectrum). Spectroscopy takes a long time per object and is expensive, so there are far more objects that only have images (photometry). In fact, surveys like Rubin/LSST image billions of objects but take spectra of only a tiny fraction. So 'how much can we know from images alone' is a real, important question.

### Data and tools used

- **Data:** SDSS DR16, 50,000 random objects via SkyServer SQL (galaxies 29,603 / stars 10,906 / quasars 9,491)

- **Tools:** Python, Google Colab, pandas, numpy, matplotlib, seaborn, scikit-learn

- **Working file:** COMP398_Independent_Study_Notebook.ipynb

## Week 3

I'm interested in astrophysics, so I picked a topic that applies machine learning to real astronomical data. SDSS is free for anyone to use, and it comes with answers set by spectroscopy (class, redshift), so it's good for learning machine learning.

In SkyServer DR16's SQL Search, I downloaded 50,000 objects as a CSV with the query below.

```sql
SELECT TOP 50000
  p.objID, p.ra, p.dec,
  p.u, p.g, p.r, p.i, p.z,
  p.psfMag_r, -- r magnitude measured as if the object were a point. needed to make the point·extended indicator
  s.class, s.z AS redshift
FROM SpecObj AS s
JOIN PhotoObj AS p ON p.objID = s.bestObjID -- link the image table (photometry) and the spectrum table for the same object
WHERE s.zWarning = 0 -- only objects whose spectrum result SDSS is confident about
  AND s.sciencePrimary = 1 -- only one main spectrum per object (no duplicates)
  AND p.clean = 1 -- only objects with clean photometry
  AND s.class IN ('STAR', 'GALAXY', 'QSO')
ORDER BY NEWID() -- shuffle randomly before picking. plain TOP 50000 only gives the front of the table, so it is not random
```

**But the data was read strangely**

- When I read the CSV and printed it, the column names were weird or there was an error.

- The cause was that the first line of a SkyServer CSV is not data but the text \#Table1. pandas read this line as the column names, so the table broke.

- **What I fixed:** if the first line starts with \#, skip it when reading. Made all column names lowercase.

**Result:** (50000, 11). Columns: objid, ra, dec, u, g, r, i, z, psfmag_r, class, redshift.

## Week 4: cleaning, color columns, first plots

```python
mags = ['u', 'g', 'r', 'i', 'z'] # the 5 filter magnitude columns
before = len(df) # number of rows before cleaning
df = df[((df[mags] > 0) & (df[mags] < 30)).all(axis=1)].copy() # pandas library: keep only rows where all 5 magnitudes are between 0~30 (removes failed values like -9999)
df['u_g'] = df['u'] - df['g'] # color = difference between the magnitudes of two neighboring filters
df['g_r'] = df['g'] - df['r']
df['r_i'] = df['r'] - df['i']
df['i_z'] = df['i'] - df['z']
df['psf_minus_model'] = df['psfmag_r'] - df['r'] # point·extended indicator: near 0 for stars·quasars, bigger for galaxies
photo_features = ['u_g', 'g_r', 'r_i', 'i_z', 'r', 'psf_minus_model'] # the 6 photometric columns to give the model
```

**Result:** 0 rows removed (all 50,000 kept). Galaxies 29,603 / stars 10,906 / quasars 9,491.

- **Magnitude (mag):** the bigger the number, the fainter. u, g, r, i, z are brightnesses taken through 5 filters, from near ultraviolet to near infrared.

**SDSS 5 filters (column names and meaning)**

| Column | Light the filter lets through (center wavelength, roughly) | Meaning                                                            |
|--------|------------------------------------------------------------|--------------------------------------------------------------------|
| u      | about 355nm                                                | near ultraviolet (light shorter than violet, invisible to the eye) |
| g      | about 470nm                                                | blue~green                                                         |
| r      | about 620nm                                                | red                                                                |
| i      | about 750nm                                                | edge of red~near infrared                                          |
| z      | about 890nm                                                | near infrared (light longer than red, invisible to the eye)        |

- Each column's value is the magnitude (brightness) when imaged through that filter only. e.g.) r = 17.5 means the brightness seen in red light is magnitude 17.5. A color column is the difference between two neighboring filters, so for example if g_r = g - r is large, it means it is brighter in red than in blue (= redder) (because a smaller magnitude number means brighter).

- **Why use colors (differences) instead of magnitudes:** say we move the same galaxy twice as far away, the light received becomes 1/4 and the magnitude grows by about 1.5 equally in every filter (gets fainter). e.g.) when near, g = 18.0, r = 17.0 -\> g_r = 1.0. Twice as far, g = 19.5, r = 18.5 -\> g_r = 1.0 unchanged. So a magnitude (r) mixes 'how far away it is' with 'how bright the galaxy really is', but in a color difference the dimming effect cancels out in the subtraction, so it shows the object's type (red or blue) more directly. However, in reality the farther it is, the more redshift pushes the spectrum itself toward longer wavelengths, which changes the color difference, and that is why redshift can be estimated from color differences.

- **redshift :** the ratio by which light's wavelength has stretched. It is bigger the farther away, because as the universe expands, the light becomes longer than when it left the galaxy.

- **PSF and psf_minus_model:** the PSF magnitude is the brightness measured assuming the object is a point. For stars that look like points (because they really are points) ·quasars (a gathering of galaxies, but so far away they look like points from Earth), the two magnitudes are almost the same so the difference is near 0, and for galaxies that look spread out, PSF collects less light so the difference is large.

```python
fig, axes = plt.subplots(1, 2, figsize=(15, 5)) # matplotlib library: 2 plot panels
sns.countplot(data=df, x='class', hue='class', palette='Set2', legend=False, ax=axes[0]) # seaborn library: count bars per type
sns.scatterplot(data=df, x='u_g', y='g_r', hue='class', alpha=0.3, s=10, palette='Set1', ax=axes[1]) # seaborn library: color-color plot, a different color per type
axes[1].set_xlim(-1, 4) # zoom in on the crowded area only (no data is deleted)
axes[1].set_ylim(-1, 3)
plt.show()
```

**\[Figure 1\] Count per type and color-color plot (u-g vs g-r)**

![Figure 1](images/image1.png)

Of the 50,000 data points, more than half (59%) are galaxies, so the types are uneven. In the color-color plot the three types mostly gather in different places, but there are also overlapping areas. 2,095 points are outside the zoomed plot.

Because the type ratio is skewed, in classification we must make sure not to miss the less common stars·quasars.

## Week 5.

- class and redshift both come from the same spectrum.

- Putting redshift in the input is like giving a hint to the answer, so it will be almost perfectly right. A, using only photometry, is the real skill.

- **What I did:** two RF classification models on the same training/test sets (80% / 20%). A = 6 photometric columns, B = 6 columns + redshift.

```python
train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['class']) # scikit-learn library: split into 40k / 10k, same type ratio
test = test.copy() # avoid a warning when adding new columns
experiments = {'A: photometry only': photo_features, # experiment A: 6 photometric columns
               'B: photometry + redshift (uses spectra)': photo_features + ['redshift']} # experiment B: + redshift (cheating)
for name, feats in experiments.items(): # A, then B
    model = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1) # scikit-learn library: 200 trees, bigger weight for less common types
    model.fit(train[feats], train['class']) # train
    pred = model.predict(test[feats]) # test
    if name.startswith('A'): # keep A only (for later analysis)
        test['pred_photo'] = pred
        model_A = model
    print(classification_report(test['class'], pred, digits=3)) # scikit-learn library: report card per type
    ConfusionMatrixDisplay.from_predictions(test['class'], pred, normalize='true', values_format='.2f', cmap='Blues') # scikit-learn library: confusion matrix (row sum = 1)
```

**What I actually understood from this code**

1.  Split the 50,000-row table into 40,000 training rows (80%) and 10,000 test rows (20%). Because of stratify, both sets keep the same ratio of galaxies 59%, stars 22%, quasars 19% (training: galaxies about 23,682 / stars about 8,725 / quasars about 7,593).

2.  **What the model receives when training:** one row = one object = 6 numbers (experiment A) + one answer name. e.g.) u_g = 0.3, g_r = 0.2, r_i = 0.1, i_z = 0.0, r = 19.1, psf_minus_model = 0.02, answer QSO.

3.  **class_weight='balanced':** weight per object = 40,000 ÷ (3 x number of that type). Galaxies about 0.56, stars about 1.53, quasars about 1.76. Getting one quasar wrong counts about 3 times more than getting one galaxy wrong because there are about 3 times fewer quasars than galaxies.

4.  **Building 1 tree (this, 200 times):**

    1.  Draw one of the 40,000 rows and put it back, 40,000 times, to make this tree's training material (some rows repeat).

    2.  At first all objects are in one box. Pick only 2 random columns out of 6 (√6 ≈ 2, the default for classification), and try a question like "psf_minus_model ≤ 0.1?" at every possible threshold.

    3.  For each question, measure the Gini (how mixed the types are) of the two boxes it splits into, and adopt the question that makes them least mixed. e.g.) a box with 6 galaxies + 4 stars: Gini = 1 - (0.6^2 + 0.4^2) = 0.48. Splitting with "psf ≤ 0.1?" gives left 4 stars + 1 galaxy (Gini 0.32), right 5 galaxies (Gini 0) -\> weighted average 0.16. It dropped from 0.48 to 0.16, so it is a good question.

> **Why the Gini formula is like this:** Gini = 1 - (p1^2 + p2^2 + …)

- **Symbols:** p = the share each type takes up inside the box. e.g.) 6 galaxies + 4 stars -\> p(galaxy) = 6 ÷ 10 = 0.6, p(star) = 4 ÷ 10 = 0.4

- **What we want:** how mixed the inside of the box is. 0 = only one type, the bigger, the more mixed

- **Why this formula:** if we draw one object from the box at random and attach one type name at random following the ratio inside the box, Gini = the probability that name is wrong

- p^2 = the probability that the drawn object is that type + the attached name is also that type (the probability of getting the same type both times, so p x p). e.g.) both galaxy = 0.6 x 0.6 = 0.36, both star = 0.4 x 0.4 = 0.16

- p1^2 + p2^2 = the probability the name is right = 0.36 + 0.16 = 0.52. Subtract from 1 to get the probability of being wrong = 1 - 0.52 = 0.48

- **Check:** a box with only 5 galaxies -\> 1 - 1^2 = 0 (not mixed at all). 5 galaxies + 5 stars -\> 1 - (0.5^2 + 0.5^2) = 0.5 (the most mixed case when there are 2 types)

- **Calculating the weighted average 0.16:** left box 4 stars + 1 galaxy -\> 1 - (0.8^2 + 0.2^2) = 1 - 0.68 = 0.32. Right box 5 galaxies -\> 0. Both boxes have 5 each, so (5 x 0.32 + 5 x 0) ÷ 10 = 0.16. The reason for weighting by the number of objects: the mixing of a box with more objects affects the result more

4.  Repeat the same thing for each split box. Stop when only one type is left in a box. Each end box remembers the ratio of types inside it.

<!-- -->

5.  **Test (predict) -**Put in only the 6 numbers of one test object (the answer is not given), and in each tree it follows the questions down to one end box and outputs that box's ratio of types. Average the ratios of the 200 trees, and the biggest type is the answer. e.g.) average galaxy 0.10, quasar 0.62, star 0.28 -\> QSO.

6.  **Grading -** Compare the model's 10,000 answers with the 10,000 true answers row by row to make the report card and the confusion matrix.

7.  **Experiment B:** 1~6 above once more with photometry + redshift.

**Results (10,000 test objects):**

|           | A: photometry only | B: photometry+ redshift |
|-----------|--------------------|-------------------------|
| accuracy  | 0.941              | 0.989                   |
| GALAXY f1 | 0.973              | 0.991                   |
| QSO f1    | 0.881              | 0.972                   |
| STAR f1   | 0.906              | 0.999                   |

The numbers above are the report card printed by classification_report in the code. Even without writing separate code to calculate f1, this function automatically calculates and shows the precision, recall, f1-score, support columns for each type and the accuracy, macro avg, weighted avg rows.

**Full report card for experiment A (photometry only)**

|              | precision | recall | f1-score | support |
|--------------|-----------|--------|----------|---------|
| GALAXY       | 0.969     | 0.978  | 0.973    | 5921    |
| QSO          | 0.866     | 0.897  | 0.881    | 1898    |
| STAR         | 0.934     | 0.880  | 0.906    | 2181    |
| accuracy     |           |        | 0.941    | 10000   |
| macro avg    | 0.923     | 0.918  | 0.920    | 10000   |
| weighted avg | 0.942     | 0.941  | 0.941    | 10000   |

**Full report card for experiment B (photometry + redshift)**

|              | precision | recall | f1-score | support |
|--------------|-----------|--------|----------|---------|
| GALAXY       | 0.987     | 0.994  | 0.991    | 5921    |
| QSO          | 0.983     | 0.960  | 0.972    | 1898    |
| STAR         | 0.998     | 1.000  | 0.999    | 2181    |
| accuracy     |           |        | 0.989    | 10000   |
| macro avg    | 0.989     | 0.985  | 0.987    | 10000   |
| weighted avg | 0.989     | 0.989  | 0.989    | 10000   |

**Meaning of the report card columns (the QSO row of experiment A as an example)**

| Column       | Meaning                                                                                                         | Reading the QSO row                                               |
|--------------|-----------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------|
| precision    | of what the model answered as this type, the share that really is this type. "can we trust what the model says" | 0.866 -\> 86.6% of what the model called quasars are real quasars |
| recall       | of the real objects of this type, the share the model found. "did it find them all"                             | 0.897 -\> found 89.7% (about 1,703) of the 1,898 real quasars     |
| f1-score     | harmonic mean of precision and recall = 2 x P x R / (P + R). Drops a lot if even one of the two is low          | 2 x 0.866 x 0.897 / (0.866 + 0.897) = 0.881                       |
| support      | the real number of that type in the test set                                                                    | 1,898 real quasars in the test set                                |
| accuracy     | share right out of all 10,000                                                                                   | A is 94.1%                                                        |
| macro avg    | average of the three types' scores, 1/3 each equally                                                            | f1: (0.973 + 0.881 + 0.906) / 3 = 0.920                           |
| weighted avg | average weighted by support (count). Many galaxies, so it is close to the galaxy score                          | f1: 0.941                                                         |

**\[Figure 2\] Confusion matrix A (photometry only)**

![Figure 2](images/image2.png)

**How to read the confusion matrix**

- Rows (labels on the left) = the true answer, columns (labels at the bottom) = the model's answer.

- One cell = the share where the truth is the row's type but the model answered the column's type. Because normalize='true', each row sums to 1. e.g.) QSO row: GALAXY 0.05, QSO 0.90, STAR 0.06 -\> of the 1,898 real quasars in the test set, about 90% are right, about 5% are mistaken for galaxies and about 6% for stars (the sum being 1.01 is due to rounding).

- Diagonal (top left -\> bottom right) = the share right. The darker the diagonal and the lighter the rest, the better the model. Cells with large values off the diagonal are pairs that are often confused (here star -\> quasar 0.07, quasar -\> star 0.06).

**\[Figure 3\] Confusion matrix B (+ redshift)**

![Figure 3](images/image3.png)

Confusion matrix A: galaxies 0.98 right. Quasars 0.90 (0.05 as galaxies, 0.06 as stars). Stars 0.88 (0.05 as galaxies, 0.07 as quasars).

**Conclusion:** as expected, B is almost perfect. But this is not because the model is good, it is because it has spectrum information. With photometry only, accuracy 94.1% is the real skill, and the most confused are quasars and stars.

**What I learned -** if a score is too good, first suspect whether the answer is leaking (experiment B).

**Note:**

- **Why f1 is not just the average:** f1 is the harmonic mean = 2 x P x R / (P + R). If even one of the two is low, the score drops a lot, which blocks the trick of being good at only one side. e.g.) if P = 1.0, R = 0.1, the plain average is 0.55 but f1 is about 0.18.

- **macro avg / weighted avg:** macro gives the three types' scores 1/3 each equally, weighted gives more weight to types with a bigger count (support).

- **class_weight='balanced' in the code:** galaxies are 59%, so to block the "when unsure, say galaxy" trick, it gives a bigger penalty for getting a less common type wrong.

### Which columns mattered for classification

**\[Figure 4\] Feature importance of classification model A**

![Figure 4](images/image4.png)

**Result:** psf_minus_model is 1st, then u_g, g_r, r_i, r, i_z.

Stars and quasars are points and galaxies are spread out, so psf_minus_model is used the most to separate galaxies.

psf_minus_model is near 0 for stars and quasars (a very bright supermassive black hole at the center of a galaxy), and a bigger value for galaxies (look spread out). So one question "psf_minus_model ≤ 0.1?" almost separates galaxies (59% of all) from the rest at once. But it does not help separate stars from quasars.

u_g catches the feature that quasars are bright in ultraviolet.

importance is how cleanly the questions with that column split the boxes , averaged over 200 trees (sum = 1). In classification, 'cleanliness' is measured by Gini impurity = 1 - (sum of each type's ratio^2), and it is 0 when only one type is left.

![Handwritten notes, page 1](images/image5.jpeg)

![Handwritten notes, page 2](images/image6.jpeg)

![Handwritten notes, page 3](images/image7.jpeg)

### At what distance are quasars wrong

- **Hypothesis:** at some redshift, quasar colors become similar to stars, so they will be wrong more often.

- **What I did:** split the 1,898 test quasars into redshift bins 0.25 wide and computed the share wrong per bin (excluding bins with fewer than 15 quasars).

```python
q = test[test['class'] == 'QSO'].copy() # pandas library: only real quasars from the test set
q['wrong'] = q['pred_photo'] != 'QSO' # True if model A says it is not a quasar
bins = np.arange(0, 4.25, 0.25) # numpy library: bin edges 0, 0.25, … 4.0
q['zbin'] = pd.cut(q['redshift'], bins) # pandas library: mark the bin for each quasar
stats = q.groupby('zbin', observed=True)['wrong'].agg(['mean', 'size']) # pandas library: share wrong and count per bin
stats = stats[stats['size'] >= 15] # drop bins with fewer than 15
```

**\[Figure 5\] Quasar misclassification rate vs redshift**

![Figure 5](images/image8.png)

| redshift bin | number of quasars | share wrong   |
|--------------|-------------------|---------------|
| 0 ~ 0.25     | 23                | 56.5%         |
| 0.25 ~ 0.5   | 72                | 36.1%         |
| 0.5 ~ 0.75   | 124               | 14.5%         |
| 0.75 ~ 2.0   | 176~227           | 0.9~6.3%      |
| 2.0 ~ 2.25   | 186               | 0.5% (lowest) |
| 2.25 ~ 2.75  | 175, 124          | 7.4%, 14.5%   |
| 2.75 ~ 3.0   | 62                | 41.9%         |
| 3.0 ~ 3.5    | 54, 25            | 33.3%, 28.0%  |

-\> When near, they are often confused with galaxies, and when far, with stars.

**Possible physical explanation:**

- Nearby quasars show even the galaxy around the quasar, so they look spread out and their colors also resemble galaxies.

- Far quasars have a galaxy around them too, but when far they just look like a point. Stars also look like points.

- **z ≈ 2.75~3.0:** hydrogen's Lyman-α line (121.6nm) is pushed to 121.6 x (1 + 2.8) ≈ 462nm, that is into the g filter, and light shorter than that is absorbed by gas, so u becomes very faint. Because of this, quasar colors overlap with star colors.

**side note:**

- **Lyman-α line (121.6nm):** the wavelength of light that a hydrogen atom's electron emits or absorbs when it moves between the second energy level and the lowest level. 121.6nm is ultraviolet so it is invisible to the eye. Quasars shine very brightly at this wavelength

- **2.8:** an example z used as the representative value of the z = 2.75~3.0 bin

- **Why 121.6 x (1 + z):** from before, 1 + z = wavelength arriving at Earth ÷ original wavelength. So arriving wavelength = original wavelength x (1 + z) = 121.6 x 3.8 ≈ 462nm

- **462nm:** falls inside the g filter (center about 470nm, passes roughly 400~550nm). That is, the bright Lyman-α light shows up in g

- **Why u becomes faint:** of the light the quasar emitted, light shorter than 121.6nm is heavily absorbed by hydrogen gas clouds on the way to us. Light arriving in the u filter (center about 355nm) had an original wavelength of 355 ÷ 3.8 ≈ 93nm, shorter than 121.6nm, so it is mostly absorbed light -\> u becomes very faint (the u magnitude number grows)

- **Why they overlap with stars:** u is faint and g is bright, so u_g grows. Normally quasars are bright in ultraviolet so u_g is small (why u_g was 2nd in classification), but at this z (redshift bin) that feature disappears and the color column values become similar to values where many stars gather. Quasars also look like points like stars (psf_minus_model ≈ 0), so that column cannot separate them either, and 41.9% are wrong in this bin

![Handwritten notes, page 4](images/image9.jpeg)

![Handwritten notes, page 5](images/image10.jpeg)

## Week 6. Predicting galaxy redshift (photo-z)

This time we predict not the type but the galaxy's redshift (a number), using only the 6 photometric columns. The reason for choosing only galaxies is that quasars have a much wider redshift range and stars have redshift almost 0, so the problem is different. From the same training/test sets as week 3, only galaxies are chosen (about 23,700 training, 5,921 test).

### How to measure the error (dz)

**Symbols:** ẑ = predicted redshift, z = true redshift (spectroscopic), dz = (ẑ - z) / (1 + z)

**What we want:** how wrong each galaxy is.

**redshift :** 1 + z = wavelength that left the star/galaxy/quasar and arrived at Earth ÷ original wavelength.

**side note:**

**Why divide by (1 + z) :** 1 + z is the factor by which the light stretched. The farther the galaxy, the more its spectrum stretches, so the same size of error is relatively less serious. So we divide to compare fairly across distances. And z is usually a small number, and then at a very small z the result could become infinitely large, so 1 is added.

**How SDSS measures the answer redshift :** it finds how far lines in the spectrum such as hydrogen lines (e.g.: 656nm, 486nm, 121.6nm) are pushed toward longer wavelengths, by matching against spectrum templates made in advance. So redshift and class come from the same spectrum, and the answer we are trying to predict is this value.

**side note:**

- **Formula:** 1 + z = observed wavelength ÷ original wavelength or z = observed wavelength ÷ original wavelength - 1

- **Original wavelength:** the wavelength of light hydrogen emits is fixed by values measured in the lab. e.g.) Hα 656.3nm, Hβ 486.1nm, Lyman-α 121.6nm

- **Observed wavelength:** the wavelength where that line actually appears in the SDSS spectrum

- **e.g.) if some galaxy's Hα appears at 721.9nm:** z = 721.9 ÷ 656.3 - 1 = 1.10 - 1 = 0.10

- **Why several lines are needed:** looking at only one line, we don't know if it is Hα or another line. All lines of the same object become (1 + z) times longer equally, so if z = 0.10, Hβ must also be at 486.1 x 1.10 = 534.7nm. If several lines fit the same z, that z is right

- SDSS stretches typical spectra (templates) of stars, galaxies, and quasars by many z values, and picks the template and z with the smallest difference from the observed spectrum. So the type of the best-fitting template becomes class, and the z at that time becomes redshift

typical error = median of \|dz\| (the error of a typical galaxy). It is the median, not the mean, so it is not shaken by a few galaxies that are badly wrong

big misses = share with \|dz\| \> 0.15 (share with a large error = share of galaxies that missed badly)

![Handwritten notes, page 6](images/image11.jpeg)

## Week 7: Linear Regression

```python
galaxy_train = train[train['class'] == 'GALAXY'] # only galaxies from the training set
galaxy_test = test[test['class'] == 'GALAXY'].copy() # only galaxies from the test set
lin = LinearRegression() # scikit-learn library: empty model
lin.fit(galaxy_train[photo_features], galaxy_train['redshift']) # train: calculate the c1~c6, d with the smallest error
galaxy_test['pred_lin'] = lin.predict(galaxy_test[photo_features]) # test: just plug into the formula and calculate (does not look at the answer)
dz_lin = (galaxy_test['pred_lin'] - galaxy_test['redshift']) / (1 + galaxy_test['redshift']) # error per galaxy
print(np.median(np.abs(dz_lin)), (np.abs(dz_lin) > 0.15).mean()) # typical error, big misses
```

**Result:**

Linear Regression: coefficients c1~c6 (number multiplied to each column)

u_g -0.0057

g_r -0.0105

r_i 0.1302

i_z 0.0538

r 0.1152

psf_minus_model 0.0570

Linear Regression: intercept d (base value)

d = -1.9872

As a formula, ẑ = -0.0057 x u_g - 0.0105 x g_r + 0.1302 x r_i + 0.0538 x i_z + 0.1152 x r + 0.0570 x psf - 1.9872.

Linear Regression: error on 5921 test galaxies

typical error (median \|dz\|) = 0.031

big misses (\|dz\| \> 0.15) = 4.5%

**side note: least squares**

- **Goal:** find the c1~c6, d that make the sum of errors ({prediction - answer}^2) as small as possible. The reason for squaring is so that + and - errors don't cancel out, and to give a bigger penalty to big errors.

**Detailed solution (with only one photometric input, to explain easily)**

**Symbols**

- n: number of training galaxies

- x: one galaxy's column value (e.g.: r_i), y: that galaxy's true z

- a: slope (how much the prediction grows when x grows by 1), b: intercept (the prediction when x = 0)

- ẑ = a·x + b: that galaxy's predicted z

- Σ (sigma): a sign meaning add up over all n galaxies. Σxy = calculate xy for each galaxy and add them all, Σx^2 = add up x^2 for every galaxy

- x̄ (x bar): the mean of the x's = Σx ÷ n, ȳ (y bar): the mean of the y's = Σy ÷ n

<!-- -->

- 

- The a and b that make the error sum S = Σ(a·x + b - y)^2 as small as possible. S is one number that changes when a, b change (the data x, y are fixed)

- If we draw S as a graph against b, it is a parabola that is convex downward (because it is a sum of squares). The same for a

- Derivative = the slope at that point. Left of the parabola's lowest point the slope is - (going down), right of it + (going up), and only exactly at the lowest point is it 0

- So if we find the point where the derivative = 0, that is the point with the smallest error sum. It can be found directly by formula without trying candidates one by one

- e.g.) if a = 0 and 2 galaxies have z = 0.04, 0.08, then S = (b - 0.04)^2 + (b - 0.08)^2. Differentiating gives 2(b - 0.04) + 2(b - 0.08) = 0 -\> b = 0.06

**2. The differentiation**

- Rule: differentiating (parentheses)^2 gives, by the chain rule, 2 x (parentheses) x (the derivative of what is inside the parentheses). Differentiating a·x + b - y inside the parentheses by b gives 1, by a gives x

- **Derivative by b = 0**

- Σ 2(a·x + b - y) = 0 -\> a·Σx + n·b - Σy = 0 (Σb = n·b) -\> dividing both sides by n gives a·x̄ + b - ȳ = 0 -\> b = ȳ - a·x̄

- **Derivative by a = 0**

- Σ 2(a·x + b - y)·x = 0 -\> a·Σx^2 + b·Σx - Σxy = 0

- Put in the b above and use Σx = n·x̄: a·Σx^2 + (ȳ - a·x̄)·n·x̄ - Σxy = 0 -\> a(Σx^2 - n·x̄^2) = Σxy - n·x̄·ȳ -\> a = (Σxy - n·x̄·ȳ) / (Σx^2 - n·x̄^2)

- Then put the a we found into the b formula to get b.

- **When there are several columns:** they are not solved one column at a time, c1~c6, d are solved all at once. So if columns carry similar information (high correlation), the c's share that information. e.g.) g_r's c being almost 0 may not be because g_r is useless, but because r_i and others already took the same information.

**For example,**

- if x2 is always the same value as x1 and the true z = 0.2·x1, then ẑ = c1·x1 + c2·x2 = (c1 + c2)·x1. As long as c1 + c2 = 0.2, (0.2, 0), (0.1, 0.1), (0, 0.2) all have the same error of 0

- Then c2 = 0 coming out does not mean x2 is useless. If x1 is removed, c2 becomes 0.2

- Real columns are not exactly the same but similar (high correlation), so least squares may give a bigger c to one side and near 0 to the other

![Handwritten notes, page 7](images/image12.jpeg)

![Handwritten notes, page 8](images/image13.jpeg)

![Handwritten notes, page 9](images/image14.jpeg)

![Handwritten notes, page 10](images/image15.jpeg)

![Handwritten notes, page 11](images/image16.jpeg)

![Handwritten notes, page 12](images/image17.jpeg)

![Handwritten notes, page 13](images/image18.jpeg)

## Week 8: Random Forest regression

```python
rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1) # scikit-learn library: empty model with 200 trees
rf.fit(galaxy_train[photo_features], galaxy_train['redshift']) # train: each tree splits galaxies into boxes with questions and remembers the z mean per box
imp_rf = pd.Series(rf.feature_importances_, index=photo_features).sort_values(ascending=False) # credit score per column
galaxy_test['pred_rf'] = rf.predict(galaxy_test[photo_features]) # test: average of the 200 trees' answers
dz_rf = (galaxy_test['pred_rf'] - galaxy_test['redshift']) / (1 + galaxy_test['redshift']) # same error formula
```

**Result:**

Random Forest: feature importance (how much each column helped)

r 0.733

g_r 0.111

r_i 0.082

psf_minus_model 0.028

i_z 0.023

u_g 0.023

Random Forest: error on 5921 test galaxies

typical error (median \|dz\|) = 0.016

big misses (\|dz\| \> 0.15) = 2.0%

**How a tree is built**

- Sum of Squared Errors = Σ(z - z̄)^2. The box's answer is the z mean z̄ inside the box, and SSE is how wrong that answer is for the galaxies in the box. e.g.) a box with z = 0.25, 0.30 -\> mean 0.275 -\> SSE = 0.025^2 + 0.025^2 = 0.00125

**What SSE does in building a tree (in order)**

- inside the box = a group of galaxies split by questions, z = the true z of one galaxy in the box, z̄ = the z mean of the training galaxies in that box

- **1. Start:** put all the training galaxies one tree received (drawn again at random by sampling with replacement from about 23,700, drawn 23700 times. But because it is sampling with replacement, not all training galaxies get in) into one box. This box's answer = the z mean of these galaxies

- **2. Choosing a question:** try splitting the box into yes (left)/no (right) with a question like "g_r ≤ 1.1?". Split by every possible threshold for each of the 6 photometric columns, and each time calculate left SSE + right SSE. Adopt the one question with the smallest sum

> **What is a threshold?** The number in the question. 1.1 in "g_r ≤ 1.1?"

- **How it is set (one column at a time):** 1. line up the galaxies in the box in order of that column's value -\> 2. the middle of two neighboring values is a threshold candidate (scikit-learn does this) -\> 3. split by each candidate and calculate left SSE + right SSE -\> 4. among all candidates of the 6 photometric columns, pick the photometric column + threshold with the smallest sum -\> one of the 6 photometric columns and one threshold are adopted to become each question

- **e.g.)** if 5 galaxies have g_r = 0.5, 0.8, 1.0, 1.2, 1.4, the candidates are 0.65, 0.9, 1.1, 1.3 (4). With n values there are n - 1 candidates. So a question is made of one of the 6 photometric columns and one of the n - 1 thresholds, by the standard of making left SSE + right SSE the smallest.

<!-- -->

- **3. Splitting:** actually put the training galaxies into two boxes with the adopted question. Each box's answer = the z mean of that box's galaxies

- **4. Repeat:** do 2~3 again for each new box. The question is chosen again from scratch for each box, so they are all different.

- **5. Stop:** if only 1 galaxy is left in a box, or the galaxies in the box all have the same z so SSE = 0 (z - z̄ = 0 for every galaxy), that box is not split further. This is an end box

- **6. Result:** the questions connect in a tree shape, and one z mean is stored in each end box. A test galaxy follows the questions down and gets the mean of the end box it arrives at as its answer (1 tree almost memorizes the training set)

- **Number example (4 galaxies for explanation, z = 0.05, 0.10, 0.25, 0.30):** the first box's mean is 0.175, SSE = 0.125^2 + 0.075^2 + 0.075^2 + 0.125^2 = 0.0425. If a question splits into {0.05, 0.10} and {0.25, 0.30}, left mean 0.075 (SSE = 0.00125), right mean 0.275 (SSE = 0.00125), sum 0.0025, a big drop, so this question is adopted. Both boxes have 2 galaxies with different z, so they are split once more, and with 1 galaxy each left (SSE 0) it stops

<!-- -->

- For each tree, draw again 23700 times by sampling with replacement from about 23,700 training galaxies (about 63% are different galaxies). And do the process above 200 times to make 200 trees that each have a different pattern.

- **predict:** one test galaxy follows the questions down in each tree and arrives at exactly one end box. The 'z mean of the training galaxies' stored in that box is that tree's answer. Averaging the 200 trees' answers gives the final answer. Here the test galaxy's true z is not shown to the model and is used only for grading

- **Calculating importance:** add the SSE reduced by each question to that question's column -\> within each tree, make the total SSE reduced by all questions sum to 1 -\> do that for all 200 trees and average. If r = 0.733, it means 'of the error the trees reduced, r questions reduced 73% on average'

![Handwritten notes, page 14](images/image19.jpeg)

![Handwritten notes, page 15](images/image20.jpeg)

![Handwritten notes, page 16](images/image21.jpeg)

![Handwritten notes, page 17](images/image22.jpeg)

![Handwritten notes, page 18](images/image23.jpeg)

### Comparing the two models

```python
lim = [0, galaxy_test['redshift'].quantile(0.99)] # pandas library: plot range = 0 ~ the top 1% point of true z
fig, axes = plt.subplots(1, 2, figsize=(12, 6)) # matplotlib library: 2 panels
for ax, col, title in [(axes[0], 'pred_lin', 'Linear Regression'), (axes[1], 'pred_rf', 'Random Forest')]:
    ax.scatter(galaxy_test['redshift'], galaxy_test[col], s=3, alpha=0.3) # one galaxy = one point. horizontal true, vertical predicted
    ax.plot(lim, lim, 'r--') # red dashed line = the reference line where prediction = truth
```

**\[Figure 6\] True z vs predicted z (LR, RF)**

![Figure 6](images/image24.png)

RF sticks closer to the red line. The red line is the real redshift answer, so RF sticking closer to the red line than LR means RF predicts better. LR is more spread out, and the points seem to predict nearby galaxies as farther and far galaxies as nearer. -\> Why?

## Week 9.

### 1. Why LR predicts nearby galaxies as far and far galaxies as near

- If the photometric values are the same, the model's answer must also be the same. But even with the same photometric values, the true z differs a little. e.g.) say there are galaxies A (z = 0.04), B (z = 0.08) with g_r = 0.8 -\> calculating the sum of error^2 for candidate answers 0.04, 0.05, 0.06, 0.07, 0.08, it is smallest at 0.06 (the mean).So in a group, galaxies with small z are predicted farther and galaxies with large z nearer. This mean is made from the z of the training galaxies, and the test galaxies' z is used only for grading.

- **Prediction:** if this is right, the slope of a straight line fit to 'true z vs predicted z' should be less than 1 and almost equal to R^2 (the share the model explained).

**side note: What R^2 is**

- **Formula:** R^2 = 1 - Σ(z - ẑ)^2 ÷ Σ(z - z̄)^2

- **Symbols:** z = the galaxy's true z, ẑ = the model's prediction, z̄ = the mean of the galaxies' true z, Σ = add over all galaxies

- **Σ(z - z̄)^2:** the sum of error^2 when answering only the mean z̄ for every galaxy without a model. That is, how spread out the true z is

- **Σ(z - ẑ)^2:** the sum of error^2 left when the model predicts

- **R^2 =** by what % the error was reduced compared to answering only the mean = the share of the true z spread that the model explained. 1 is perfect, 0 is the same as answering only the mean

- **For example,** galaxies A, B, C have true z = 0.1, 0.3, 0.5. The model's predictions are 0.14, 0.30, 0.46

  1.  **Without a model:** the simplest way is to answer only the mean z for any galaxy. Mean = (0.1 + 0.3 + 0.5) ÷ 3 = 0.3. Then A is wrong by 0.2, B by 0, C by 0.2. Squaring and adding the wrong amounts gives 0.2^2 + 0^2 + 0.2^2 = 0.08. This is Σ(z - z̄)^2 = the amount wrong when answering only the mean

  2.  **Using the model:** A is wrong by 0.14 - 0.1 = 0.04, B by 0, C by 0.5 - 0.46 = 0.04. Squaring and adding gives 0.0016 + 0 + 0.0016 = 0.0032. This is Σ(z - ẑ)^2 = the amount still wrong even when answering with the model

  3.  **Compare:** 0.0032 ÷ 0.08 = 0.04. Even with the model, 4% of the amount wrong when answering only the mean remains

  4.  **R^2:** 1 - 0.04 = 0.96. The model removed 96% of the amount that was wrong when answering only the mean. This is called "the share the model explained"

  5.  **Why compare with the mean?:** answering only the mean is the easiest way that uses no information, so it becomes the baseline for seeing how much better the model is

  6.  **Why square:** A is wrong because the prediction is too big (+), C because it is too small (-). Just adding them, +0.04 and -0.04 cancel to 0, so we square to make both +

- **Why it should equal the slope:** in least-squares LR, the slope of the "true z vs predicted z" line becomes mathematically equal to R^2 (exactly on the training data, almost on the test data). So our results were also almost the same, slope = 0.815, R^2 = 0.814. The smaller R^2 is than 1 (the bigger the part the model doesn't know), the more the predictions are pulled toward the mean

```python
slope = np.polyfit(galaxy_test['redshift'], galaxy_test['pred_lin'], 1)[0] # numpy library: fit a line to true z vs predicted z and keep only the slope
r2 = lin.score(galaxy_test[photo_features], galaxy_test['redshift']) # scikit-learn library: R^2
print(f'slope = {slope:.3f}, R^2 = {r2:.3f}')
```

- **Result:** slope = 0.815, R^2 = 0.814.

- **Conclusion:** as expected. When the true z grows by 0.1, the prediction grows by only 0.0815. The reason LR is more spread out is that it is a straight line and cannot follow a curved relation (e.g.: LR always raises z by the same amount every time g_r goes up by 0.2, but real galaxies rise slowly at first and quickly later).

### Error-by-distance table: 40% of the galaxies were missing

- **What I did:** split the test galaxies into true z bins 0.05 wide, and for each bin calculated bias (median of signed dz, -nearer +farther) and miss (share with \|dz\| \> 0.15). At first the bins were made only for 0~0.5.

- **Problem found:** adding up all bin n gave 3,584, but the test set has 5,921. About 40% were missing. The n of the very last bin even went up.

- **Prediction:** there are many galaxies with z \> 0.5. Then the first explanation that 'galaxies are mostly z = 0.05~0.2' is wrong.

- **What I fixed:** widened the bins to 0~1.0 and printed the z distribution with describe().

```python
bins = np.arange(0, 1.05, 0.05) # numpy library: bins 0 ~ 1.0
galaxy_test['zbin'] = pd.cut(galaxy_test['redshift'], bins) # pandas library: mark the bin for each galaxy
for zbin, g in galaxy_test.groupby('zbin', observed=True): # pandas library: for each bin
    bias = g['dz_lin'].median() # median of the signed error
    miss = (g['dz_lin'].abs() > 0.15).mean() # mean of True=1, False=0 = share
```

**\[Figure 7\] Bias and big misses by distance (LR, RF)**

![Figure 7](images/image25.png)

- **Result:** median 0.437, mean 0.400, 25~75% = 0.160~0.568, 34 galaxies with z \> 1.0. Bin n has 2 peaks (614 at 0.075, 643 at 0.525), and few in between at 0.2~0.35.

- 

- **side note: what each of the numbers above is** (all about the true z of the 5,921 test galaxies. Printed by describe())

  - **Median 0.437:** the z of the galaxy exactly in the middle (the 2,961st) when the 5,921 true z values are lined up from smallest

  - **Mean 0.400:** all 5,921 true z values added and divided by 5,921. Smaller than the median because of the near group

  - **25~75% = 0.160~0.568:** when lined up, the z of the galaxy at 25% from the front (about the 1,480th) is 0.160, at 75% (about the 4,441st) 0.568. That is, the middle half of the galaxies are between z = 0.160~0.568

  - **34 galaxies with z \> 1.0:** the number of galaxies left out of the table because the bins were made only up to 0~1.0

  - **2 peaks:** reading the number of galaxies per bin (n) from the top, it is high at 614 in the (0.05, 0.10\] bin, drops to 214~286 in the 0.2~0.35 bins, and is high again at 643 in the (0.50, 0.55\] bin. It means there are two lumps, a near group and a far group

| distance | bias LR         | bias RF    | miss LR | miss RF  |
|----------|-----------------|------------|---------|----------|
| 0.025    | +0.043          | +0.014     | 23.0%   | 5.5%     |
| 0.225    | -0.004          | +0.003     | 14.5%   | 6.5%     |
| 0.4~0.6  | -0.001 ~ +0.011 | 0 ~ +0.005 | 0~0.3%  | 0.3~0.8% |
| 0.975    | -0.151          | -0.093     | 55.6%   | 11.1%    |

- **Reading the table:**

  - **distance:** the middle value of the bin (z_center). e.g.) 0.025 = the bin of galaxies with true z = 0~0.05. 0.4~0.6 is the 4 bins in between (0.425, 0.475, 0.525, 0.575) grouped into one row and written as a range (all four bins have bias near 0 and miss under 1%, so they were grouped into one row in the table)

  - **bias LR / bias RF:** the median of the bin's galaxies' dz (sign kept) when lined up. + means generally predicted farther, - nearer. e.g.) 0.025 bin bias LR = +0.043 = typically predicted farther by 4.3% of (1 + z). 0.975 bin = -0.151 = typically nearer by 15.1%

  - **miss LR / miss RF:** the share of the bin's galaxies with \|dz\| \> 0.15 (missed badly). e.g.) of the 217 galaxies in the 0.025 bin, miss LR 23.0% = about 50, miss RF 5.5% = about 12. Of the 27 galaxies in the 0.975 bin, miss LR 55.6% = 15

  - the near side has + bias, the far side - -\> pulled toward the mean (about 0.4). miss is large at the very front (0.025), the middle (0.225), and the very end (0.975)

- **Conclusion:** the data is split into a near group (SDSS early sample) and a far group (far, red galaxies picked by BOSS, a later stage). LR is pulled toward the mean z ≈ 0.4. The places that are badly wrong are very nearby galaxies, 0.225, and very far galaxies.

**Hypothesis 1: it is often wrong at distances with few training galaxies**

- **What I did:** counted the number of training galaxies (n_train) per bin and put it next to miss.

- **Result:** right for z \> 0.85 (n_train = 264 -\> 132 -\> 103, miss_lin = 10.4% -\> 19.4% -\> 55.6%). But 0.725 has n_train = 690, fewer than 0.025 (915) or 0.225 (828), and still has miss 0~0.6%, almost never wrong. Conversely, 0.025 and 0.225 have more training galaxies but are often wrong.

- **Conclusion:** only half right. -\> there are more causes.

**Hypothesis 1-2: it is wrong at distances where colors are spread out**

- In hypothesis 1, 0.725 was almost never wrong even with fewer training galaxies, and 0.025, 0.225 were often wrong even with more -\> the kinds of galaxies mixed in differ by distance? -\> the evidence is the way SDSS picked galaxies to observe: for the far group BOSS deliberately chose only bright, red galaxies, and the near group was chosen by brightness only (r \< 17.77), so both red and blue galaxies are in it

  - **What g_r is:** g magnitude - r magnitude. The g filter is centered at about 470nm (blue~green), r at about 620nm (red). A bigger magnitude number means fainter, so a large g_r = fainter in g and brighter in r = more light on the red side = red

  - **Red galaxies:** almost no new stars forming, mostly old stars -\> light concentrated on the red side -\> large g_r. Their colors are fairly similar to each other

  - **Blue galaxies:** many hot, blue newly forming stars -\> small g_r. Their colors vary depending on how many stars are forming.

  - The near group mixes both types, so at the same z there are galaxies with large and small g_r together -\> the colors split into two branches (z = 0~0.17 in Figure 9 below). The far group in the data is mostly red galaxies chosen by BOSS, so its colors gather in one line (band). With two color branches, color -\> z is not set to one answer, so it will be hard to predict = the reason this hypothesis came up

  - **Near galaxy = young galaxy? :** light takes time to travel, so a near galaxy is seen almost as it is now, and a far galaxy as it was long ago when its light left. Near galaxies did not form more recently. The expansion of the universe stretches light's wavelength and makes redshift, and it is not the reason the near group mixes two types. The real reason the two types are mixed could be confirmed in how SDSS chose its galaxies (selection).

  - **How the near group was chosen:** mostly from the SDSS main galaxy sample before BOSS. The rule is that if the brightness on the sky is brighter than about r magnitude 17.77, take spectra of all of them regardless of color -\> both red and blue galaxies get in

  - **How the far group was chosen:** mostly from BOSS. At far distances most galaxies are too faint to observe. BOSS picked, by color, only red galaxies that are truly very bright and massive. Because they are far, their brightness on the sky is actually fainter (down to about magnitude 19~20). That is, the near group's rule is every galaxy that looks bright on the sky, and the far group's is only truly bright red galaxies

  - **Are far galaxies always red? :** there are also many far, bright blue galaxies. In fact, in the early universe, blue galaxies forming many stars were more common. The far group is red because BOSS chose red galaxies. The reasons for choosing them: (1) BOSS's goal was to measure the large structure of the universe (how galaxies gather), and massive red galaxies are mostly where many galaxies gather (2) red galaxies have a clear step in their spectrum (where the light suddenly drops near about 400nm), so z can be measured accurately even with a short exposure (3) red galaxies have similar colors to each other, so they can be picked in advance from image colors alone. Blue galaxies vary in color, so it is hard to pick them by color alone.

  - The way the galaxies were chosen is a fact SDSS published (the cause). -\> So the prediction that the near group, with two color branches, will have larger errors is the hypothesis

  - **Careful:** the farther away (the bigger the redshift), two things happen at once. (1) Less light arrives, so it becomes fainter in every filter (the magnitude number grows). (2) The spectrum is pushed toward longer wavelengths, so g_r grows (looks redder). So here red/blue galaxy means the original color compared at the same distance. Also, farther is fainter is only true on average: a truly very bright far galaxy can look brighter than a truly faint near galaxy (that is why there are near tail galaxies that are faint with r = 18~22)

**\[Figure 9\] g - r color vs true redshift of the training galaxies**

![Figure 9](images/image26.png)

0~0.17 two branches / 0.17~0.35 thin band 1.1 -\> 1.75 / 0.35~0.45 flat, thickness about 0.2 (1.7~1.9) / 0.45~0.65 spread like a circle (1.3~1.9) / after 0.65 sparse, a cluster at z ≈ 0.8, g_r ≈ 0.5.

At 0.45~0.65 g_r is widely spread but miss is 0~1%. It does not fit "if colors spread, it is wrong".

- **Revised hypothesis:** once z goes above about 0.38, g_r no longer grows so it cannot tell z, but r_i starts growing instead and will tell z. So it was changed from wrong if g_r alone is spread out to wrong only when all colors (g_r, r_i, etc.) are spread out.

  1.  A red galaxy's spectrum has a bent step near wavelength 400nm. Shorter wavelengths than the step (left) have little light (dark), longer wavelengths (right) have a lot of light (bright)

  2.  The g filter is a box that takes light of roughly 400~550nm, the r filter roughly 550~700nm, and the i filter roughly 700~850nm

  3.  When z grows, the step moves to the right. Visible step position = 400nm x (1 + z). If z = 0, 400nm, if z = 0.2, 480nm, if z = 0.38, 400 x 1.38 ≈ 550nm

  4.  At z = 0~0.38 as the step moves right inside the g box, more of the dark part comes into the g box -\> only g gets fainter and fainter -\> g_r (= g - r) keeps growing -\> looking at g_r tells z

  5.  z ≈ 0.38 is where the step arrives at the border of g and r. The g box is now all dark part

  6.  At z = 0.38 now the r box also starts getting fainter, so g and r get fainter together -\> their difference g_r no longer grows -\> g_r cannot tell z apart. Instead, only r gets fainter and i is still bright, so r_i (= r - i) starts growing -\> looking at r_i tells z

  7.  So even if one color (g_r) becomes useless, if another color (r_i) tells z instead, the model will not be wrong. The model is wrong when all colors are spread out so no color can tell z

**-\> Prediction for the new hypothesis:** in r_i vs z, 0.45~0.65 is a rising band, 0~0.35 is almost flat.

**\[Figure 10\] r - i color vs true redshift of the training galaxies**

![Figure 10](images/image27.png)

- **Compared with the prediction:** the 0.45~0.65 band is right. 0~0.35 flat is wrong (rises little by little from the start).

- **Conclusion:** the reason it was not wrong at 0.45~0.65 is that r_i is a band. The faint cluster at z ≈ 0.8 is far blue galaxies, and looking at color alone (g_r ≈ 0.5, r_i ≈ 0.5) they look like near galaxies, so z is predicted too small -\> the reason the far side's bias is negative. Final hypothesis 1-2: it is wrong if all colors are spread out, or if the color is the same as galaxies at another distance.

**Hypothesis 2: the reason r's importance (contribution) is large is that r separates the two groups**

**Why this hypothesis came up:** hypotheses 1, 1-2 are about "where and why it is wrong", and hypothesis 2 is about "why the model uses r so much". In the RF results r's importance was 0.733, much bigger than the other columns, and at first I explained it only with "SDSS only observed galaxies with r \< 17.77". But I found two lumps, the near group and the far group, in the error-by-distance table, so I made the hypothesis that "one r question splits the two groups at once, so the credit piled up on r". Knowing this lets us examine whether r can send galaxies at the border to the wrong group (hypothesis 4 below). It was checked together in the same notebook cell as hypothesis 1

**recap:** in RF regression r's importance = 0.733. It means that of the error (SSE) the 200 trees reduced by splitting boxes with questions, "r ≤ something?" questions reduced 73.3% on average. That is, of the 6 columns the trees used r the most and the most effectively (the rest g_r = 0.111, r_i = 0.082, psf = 0.028, i_z = 0.023, u_g = 0.023)

- **Careful:** importance is "how much it was used", not "whether it is necessary"

To check this, I overlaid the r histograms of the near group (z \< 0.25) and the far group (z ≥ 0.35).

**\[Figure 8\] r distribution of the two groups**

![Figure 8](images/image28.png)

The near group peaks at r ≈ 17.5 and cuts off sharply near 17.8 (the SDSS early sample's rule r \< 17.77 shows as is). The far group peaks at r ≈ 20.5.

**Conclusion:** most are separated by r -\> right. But the overlapping part of the near group cannot be told apart from the far group by r alone.

**Hypothesis 3: at 0.225, r actually confuses the model**

- **Why:** at 0.17~0.35 g_r is a thin band, so it is easy by color, yet it is often wrong at 0.225. r might send galaxies at the border of the two groups to the wrong group.

-\> In the near group (z \< 0.25) r is mostly smaller than 17.77 (bright), in the far group (z ≥ 0.35) r is mostly large (faint, peak 20.5). As seen in Figure 8, the two groups are mostly separated by r, but near r = 17.8 the two groups overlap a little

-\> RF's trees use r a lot (importance = 0.733). For example, a tree's first question is like is r smaller than 17.8?. Yes -\> sent toward the box where near galaxies gather, no -\> toward the box where far galaxies gather. In the end the prediction is the z mean of the galaxies in that box

**(Why z = 0.225 is at the border:** 0.225 is almost the farthest side of the near group (just below 0.25), so it is among the faintest within the near group. So its r is near 17.8, that is, where the two groups overlap)

-\> If a z = 0.225 galaxy's r is even a little bigger than the cutoff, it falls to no at that question and goes into the box of far galaxies. That box's z mean is around 0.4~0.5, so a galaxy that is really at 0.225 is predicted much farther -\> miss

-\> It might be wrong because r first sends a galaxy, which could be predicted right by color (g_r) alone, to the wrong side. If right, removing r should lower the miss at 0.225

-\> Ran RF again with the same settings, removing only r.

- **Result:** 0.225 miss 6.5% -\> 10.3% (went up instead). typical error 0.016 -\> 0.018 (only a little). 0.825 went 0% -\> 10.3%, 0.925 and 0.975 went 12.9%, 11.1% -\> 19.4%, 18.5%.

- **Conclusion:** hypothesis 3 wrong. r's importance is 0.733, but removing it raised the error only a little. The photometric columns carry the same information, so they take its place. Where r is really needed is far blue galaxies (faint = far). But bins with about 100 galaxies could be chance (e.g.: 0.825 has 87, so 10.3% is 9).

**Hypothesis 4: looking directly at the galaxies wrong at 0.225**

Printed all galaxies with 0.2 \< z ≤ 0.25 and RF \|dz\| \> 0.15.

**-\> Result (14):** the predictions of all 14 are 0.41~0.77 (all farther). r of all 14 is 20.0~22.2 (much fainter than the near group's rule). 12 have g_r below 1.2 (bluer than the red-galaxy band at this distance). 5 have psf_minus_model below 0.1 (look like points).

- **First interpretation:** r said 'faint = far' and sent them to the far group, and color could not correct it either.

**-\> Check:** predicted the same 14 with the model without r -\> all 14 are still 0.41~0.82. Mean prediction: with r 0.543, without r 0.577. 4 went farther when r was removed.

-\> The main culprit is not r but color. By color alone they already look like far galaxies, and r actually pulls a few of them nearer. That is why it got worse when r was removed. With only the 6 photometric columns there is no way to tell these galaxies apart.

**Felt it was suddenly going off track and stopped here**

- There are 3 candidates for why the color looks like a far galaxy (faint so the color measurement error is large, an unusual galaxy, the spectroscopic redshift itself is wrong). To check candidate 1, I thought about getting the photometric error columns from SkyServer.

- But these 14 are only about 12% of the about 118 badly missed galaxies, and even if confirmed it is not a way to fix the model. I judged that rather than focusing on that, improving the model by applying what I hadn't done yet would be better overall.

## Model improvement

### Polynomial features + Ridge

- **Hypothesis:** LR is wrong because (1) it is a straight line and cannot follow a curved relation and (2) it cannot use combinations of photometric columns. Adding square columns and product columns should improve both -\> better than LR, and especially the 23% miss of very nearby galaxies (0.025) should drop.

  - **(1) Curved relation:** LR's formula is ẑ = c1 x g_r + c2 x r + ... + b. It is a straight line where ẑ also grows steadily when a column grows steadily, so it cannot follow the curved relation between color and z. Adding a square column (e.g.: g_r^2) lets the line bend thanks to c x g_r^2

  - **(2) Combinations of photometric columns:** the effect of brightness (r) on z changes depending on color (g_r). e.g.: blue but bright means near = even at the same brightness, the distance it means differs depending on whether it is a blue galaxy or a red galaxy

  - **Why LR cannot do (2):** in the formula above, when r grows by 1, ẑ always changes by c2. Whatever g_r is, c2 is fixed as one number. e.g.: if c2 = 0.05, whether a blue or red galaxy, when r grows by 1 z grows by the same 0.05 -\> there is no way to express that the meaning of brightness changes with color

  - **How a product column solves (2):** adding the column g_r x r gives ẑ = c1 x g_r + c2 x r + c3 x (g_r x r) + ... + b. The amount ẑ changes when r grows by 1 = c2 + c3 x g_r -\> it depends on g_r. e.g.: if c2 = 0.02, c3 = 0.03, a blue galaxy (g_r = 0.3) gets 0.02 + 0.03 x 0.3 = 0.029, a red galaxy (g_r = 1.0) gets 0.02 + 0.03 x 1.0 = 0.05. The same change in brightness becomes a different change in z depending on color = combination

  - **What about Ridge?** What makes the combinations is the product columns, and Ridge is a safety device that keeps the model from memorizing the training data even when there are many columns

```python
poly = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), StandardScaler(), Ridge(alpha=1.0)) # scikit-learn library: 1 6 columns -> 27 2 match sizes 3 Ridge
poly.fit(galaxy_train[photo_features], galaxy_train['redshift']) # train
galaxy_test['pred_poly'] = poly.predict(galaxy_test[photo_features]) # test
dz_poly = (galaxy_test['pred_poly'] - galaxy_test['redshift']) / (1 + galaxy_test['redshift']) # same error formula
```

PolynomialFeatures makes square columns and product columns from the 6 original columns, 27 columns in all. These columns are also just columns holding numbers, so from the model's point of view it is the same as a straight-line model with 27 columns -\> c can be found with the same least squares as LR. StandardScaler matches the column sizes (r^2 is around 300, g_r^2 around 1, so they are not equal). Ridge blocks the risk of memorizing that comes with more columns.

**side note:**

**27 columns:** if the 6 original columns are called A, B, C, D, E, F, the columns PolynomialFeatures(degree=2, include_bias=False) makes are the original columns (A, B, C, D, E, F -\> 6), square columns (A^2, B^2, ..., F^2 -\> 6), products of two columns (A x B, A x C, ... -\> 15). Pairing each of the 6 columns with the other 5 gives 6 x 5 = 30, but A x B and B x A are the same column, so each was counted twice -\> 30 ÷ 2 = 15. The total is 6 + 6 + 15 = 27 (include_bias=False means do not add a column where every galaxy is 1. That column has no information and b does the same job)

**Why more columns make memorizing easier:** each c (coefficient) is a knob the model can turn. With 6 columns there are 7 knobs (6 c + b), with 27, 28. The z of the training galaxies has chance (noise) like measurement error mixed in besides the real relation. With many knobs, there is room to turn them to match even that chance. e.g.: 2 points can always be passed exactly by a straight line (2 knobs), 3 points by a parabola (3 knobs). On the training data the error is 0, but it memorized even the noise, so it is wrong on new galaxies (test). (We have many training galaxies, so 28 knobs cannot memorize completely, the risk just grows)

More columns create columns with almost the same information (e.g.: r and r^2 grow together and shrink together). With two such columns, the model can cancel big numbers against each other to match a small difference. Let's look at a very simple example with only 2 columns. Say columns P and Q hold almost the same value. For example, if the same galaxy's brightness is measured twice and put in column P and column Q, the two values are almost the same and differ only a tiny bit because of measurement error (e.g.: P = 2.00, Q = 2.01).

When the coefficients are c_P (the number multiplied to column P) and c_Q (the number multiplied to column Q), the model's formula is ẑ = c_P x P + c_Q x Q (b is left out to keep it simple, it is really there). When ẑ = 1 x P is the true answer, if P and Q are the same, ẑ = c_P x P + c_Q x P = (c_P + c_Q) x P. So as long as c_P + c_Q = 1, ẑ = 1 x P, the same as the true answer. e.g.: (c_P, c_Q) = (1, 0), (0.5, 0.5), (1001, -1000) all sum to 1. Putting in a galaxy with P = Q = 2 gives 1 x 2 + 0 x 2 = 2, 0.5 x 2 + 0.5 x 2 = 2, 1001 x 2 - 1000 x 2 = 2 -\> all 2

Small c = the case like (0.5, 0.5) where the two columns share the work half and half. The two columns are the same information, so the c's also come out similar. Large c = the case like (1001, -1000) where very big numbers subtract from each other and by chance sum to 1. On the training data both get almost the same score, but large c works by blowing up the tiny difference between P and Q by 1000 times, so if the training galaxies' noise happens to line up with that tiny difference, the model can go to such c to match it.

If a new galaxy's P, Q are P = 2.00, Q = 2.01 (the true answer is 1 x 2.00 = 2), small c: 0.5 x 2.00 + 0.5 x 2.01 = 1.000 + 1.005 = 2.005 (almost right), large c: 1001 x 2.00 - 1000 x 2.01 = 2002 - 2010 = -8 (a wild answer)

So if c is large, the answer swings a lot (by 10 or more) even with a tiny difference in the columns (0.01). Such sensitivity is usually a result fit to chance in the training data, so c is large = a sign that it likely memorized (not always)

Ridge picks the c that makes the sum of squared errors + alpha x (sum of all c squared) as small as possible. In the example above, the sum of c squared is small c: 0.5^2 + 0.5^2 = 0.5, large c: 1001^2 + 1000^2 ≈ 2000000. If the errors are about the same, it picks the small c with a much smaller penalty -\> stable on new galaxies too. The bigger alpha, the stronger the penalty, making c even smaller

| z_center | LR    | Poly + Ridge | RF    |
|----------|-------|--------------|-------|
| 0.025    | 23.0% | 11.5%        | 5.5%  |
| 0.075    | 7.2%  | 3.3%         | 1.0%  |
| 0.225    | 14.5% | 7.9%         | 6.5%  |
| 0.275    | 7.2%  | 4.5%         | 4.9%  |
| 0.375    | 1.6%  | 2.3%         | 2.3%  |
| 0.975    | 55.6% | 14.8%        | 11.1% |

- **Result:** typical error 0.031 -\> 0.023, big misses 4.5% -\> 2.9%. The miss at 0.025 is halved.

- **Unexpected:** at z_center = 0.275 it is a little better than RF. At z_center = 0.325~0.575 it is very slightly worse than LR (a difference of a few galaxies).

- **Conclusion:** curved relation + column combinations confirmed by experiment. It closes about half of the gap between LR and RF.

### (Done as a bonus after the last meeting) Cross-validation + grid search

- The polynomial features + Ridge code above had two values that a person must set in advance rather than the model learning them (degree and alpha). Back then I picked degree = 2, alpha = 1.0 without a reason. What the two values are, and why they should be chosen properly.

  - **degree:** the number that sets up to how many times PolynomialFeatures multiplies the photometric columns to make new columns. If there are only two photometric columns g_r and r, degree 1 = g_r, r (original columns only, i.e. the same straight line as LR) / degree 2 = adds g_r^2, r^2, g_r x r (columns multiplied twice) / degree 3 = also adds g_r^3, r^3, g_r^2 x r, g_r x r^2 (columns multiplied three times). The bigger the degree, the more times and the more complexly the line can bend, but there are also more columns. With our 6 columns, degree 1 = 6 columns, 2 = 27 columns, 3 = 83 columns. The more columns, the more likely the model memorizes, as said before.

  - **alpha:** the strength of the Ridge penalty. Ridge picks the c that makes the sum of squared errors + alpha x (sum of all c squared) as small as possible. If alpha is close to 0 (e.g.: 0.01) there is almost no penalty, so it is almost the same as plain least squares, and if it is large it presses c down hard to make it small. If c is pressed too hard, the square columns·product columns can't do their job, so the curve straightens out again

  - fit learns only c and b. degree and alpha are values that must be set before fit starts, so the model cannot choose them itself. So we have to try several values ourselves and choose (= grid search)

  - If we try several settings and pick the one with the best test score, that setting was chosen to fit the test galaxies. Then the test set is no longer a problem seen for the first time, so the test score comes out better than it really is. For example, it is like looking at the exam questions in advance and choosing how to study. So the settings are chosen with cross-validation inside the training set only, and the test set is used only once at the very end.

-\> Predicted that it gets better as degree grows, and that an appropriate alpha would be needed as the number of columns grows.

```python
def median_dz(y_true, y_pred): # our scoring rule = typical error
    return np.median(np.abs((y_pred - y_true) / (1 + y_true)))
scorer = make_scorer(median_dz, greater_is_better=False) # scikit-learn library: register as a smaller-is-better score
param_grid = {'polynomialfeatures__degree': [1, 2, 3], 'ridge__alpha': [0.01, 0.1, 1, 10, 100]} # 15 combinations
search = GridSearchCV(poly, param_grid, scoring=scorer, cv=5, n_jobs=-1) # scikit-learn library: 5-fold cross-validation per combination = 75 trainings
search.fit(galaxy_train[photo_features], galaxy_train['redshift']) # uses the training set only
```

**What the code and cross-validation do:** each of the 15 setting combinations is scored inside the training set only, and the best combination is picked.

1.  **Making the scoring rule (median_dz, make_scorer):** median_dz calculates \|predicted z - true z\| ÷ (1 + true z) for each galaxy and returns the median = the typical error we have used all along. scikit-learn treats a bigger score as better, so greater_is_better=False tells it this score is better when smaller

2.  **Candidate combinations (param_grid):** 3 degrees (1, 2, 3) x 5 alphas (0.01, 0.1, 1, 10, 100) = 15 combinations. The number of columns is 6 for degree 1, 27 for 2, 83 for 3 (56 cubes x products of three columns added to the 27). The alphas were chosen to grow by 10 times, sweeping widely from a weak penalty to a very strong penalty

3.  **5-fold cross-validation (cv=5):** split the training galaxies into 5 groups (A, B, C, D, E). The 1st time train on B~E, score on A. Round 2 train on A, C, D, E, score on B. ... Round 5 train on A~D, score on E. The average of the 5 scores = that combination's cross-validation score. Every training galaxy becomes the scoring set exactly once

4.  With only one split, the score swings if hard galaxies happen to pile into or miss the scoring set, so it is better to split and measure several times. Averaging 5 times cancels out that mixed-in luck, so the combinations can be compared more fairly. Averaging 5 times gives 15 combinations x 5 rounds = 75.

5.  When it ends GridSearchCV trains once more on the whole training set with the combination with the best cross-validation score (scikit-learn default). Scoring that model once on the test set is the result below

| degree \\ alpha | 0.01   | 0.1    | 1      | 10     | 100    |
|-----------------|--------|--------|--------|--------|--------|
| 1               | 0.0318 | 0.0318 | 0.0318 | 0.0318 | 0.0317 |
| 2               | 0.0231 | 0.0230 | 0.0227 | 0.0249 | 0.0273 |
| 3               | 0.0198 | 0.0200 | 0.0203 | 0.0216 | 0.0245 |

Rows = degree, columns = alpha, numbers = that combination's cross-validation typical error (smaller is better). 0.0227 is the degree = 2, alpha = 1 used earlier (the best in the degree 2 row), 0.0198 is the overall best, degree = 3, alpha = 0.01. The reason the degree 1 row is almost the same 0.0318 regardless of alpha is that with only 6 columns there is almost no risk of memorizing, so the penalty has nothing to do. In the degree 2, 3 rows it gets worse as alpha grows (going right).

**Result:** best combination degree = 3, alpha = 0.01. Cross-validation 0.020 = test 0.020. Test big misses 2.9% -\> 2.5%.

**Cross-validation 0.020 = test 0.020 means** the score measured inside the training set is the same as the score on the never-seen test set -\> cross-validation predicted the test score well in advance, and even though we chose without looking at the test set, it works well (choosing without leakage worked properly)

**big misses 2.9% -\> 2.5%:** fewer galaxies missed badly than the degree = 2, alpha = 1 model (2.9%)

**Compared with the prediction,** degree is right (the curved relation is the biggest cause). alpha is wrong. The weakest penalty was the best. There are many galaxies, over 20,000, so even using 83 columns the risk of memorizing seems small. A strong penalty like alpha = 100 presses the curve down and actually makes it worse.

**Limitation:** the best value is at the edge of the tested range. Widening it might be better, but the difference between 0.01 and 0.1 is 0.0002, so probably not by much.

### MLP

- **Prediction:** a little better than Poly + Ridge and similar to RF (because curves are possible).

```python
mlp = make_pipeline(StandardScaler(), # match column sizes (neural networks are sensitive to size)
                    MLPRegressor(hidden_layer_sizes=(64, 64), early_stopping=True, max_iter=500, random_state=42)) # scikit-learn library: 2 hidden layers x 64 neurons
mlp.fit(galaxy_train[photo_features], galaxy_train['redshift']) # train (fixes the weights little by little in the direction that lowers the error)
galaxy_test['pred_mlp'] = mlp.predict(galaxy_test[photo_features]) # test
```

**What I understood:** as an analogy, think of sending one galaxy into a contest, the judging goes in three stages, and the score at the end is the predicted z. Neurons are the judges.

1.  One galaxy's 6 photometric columns (x1~x6). First StandardScaler (standardization) does '(value - mean) ÷ standard deviation' for each column to make all columns a similar size. Otherwise a column with big numbers (e.g.: magnitude near 20) has a bigger effect than a small column (e.g.: color near 0.5) for no reason

2.  Round 1 64 neurons each have their own scoring standard. Standard = 6 weights(w) (w1~w6) to multiply the 6 photometric columns by + 1 base score (bias, b). Score = w1 x x1 + w2 x x2 + ... + w6 x x6 + b. If the score is below 0 it is changed to 0. (=this galaxy has no feature I look for, nothing to say). Each judge has a different scoring standard, so each looks at a different feature (e.g.: one asks "is it red and faint", another "is it blue and bright"). e.g.: if there are only x = (1, 2) and a judge has w = (0.5, -1), b = 0.2, then 0.5 x 1 + (-1) x 2 + 0.2 = -1.3 -\> below 0, so 0 points. With 64 judges, the total weights used are 6 x 64 = 384, and b is 1 per judge, 64

3.  There are another 64 round-2 judges, and these people don't look at the galaxy's photometric information directly. Instead they take the 64 scores from the 64 round-1 judges as input. Each has 64 weights to multiply the 64 scores by + 1 b, and scores with the same rule (add up, 0 if negative). That is, the weights decide how much to trust which round-1 judge, and they look at more complex features combining several features (e.g.: red and faint but small r_i). The weights used here are 64 x 64 = 4,096, b 64

4.  The 64 round-2 scores x 64 weights + 1 b added up is the predicted z as is. Here it is not cut at 0 (because it is regression where the answer is one number)

5.  One judge's score is a bent-line shape "0 and then going up in a straight line from some point". Adding dozens of lines that bend at different points gives a line bent many times, and with many bends it looks like a smooth curve. So it can follow the curved relation between color and z

6.  At first all weights are random (random_state=42 is the number that makes that randomness the same every time). Training galaxies go in, it looks at the difference (error) between predicted z and true z, and fixes all weights and b little by little in the direction that lowers the error. The method that decides which direction to fix is gradient descent(GD), and Adam is a variant that automatically adjusts the step size of the fix for each weight

7.  early_stopping=True sets aside 10% of the training galaxies as a test set, and stops if that score does not get better 10 times in a row (scikit-learn default). max_iter=500 means it goes over the training data at most 500 rounds.

**\[Figure 11\] True z vs predicted z of the four models**

![Figure 11](images/image29.png)

**\[Figure 12\] Big misses by distance of the four models**

![Figure 12](images/image30.png)

| Model                | typical error | big misses |
|----------------------|---------------|------------|
| Linear               | 0.031         | 4.5%       |
| Poly + Ridge (tuned) | 0.020         | 2.5%       |
| MLP                  | 0.019         | 2.0%       |
| Random Forest        | 0.016         | 2.0%       |

- MLP is better than Poly + Ridge and its big misses are the same as RF.

- No model is 1st at every distance. MLP is better in the near group (0.075~0.175) and at 0.275 (e.g.: at 0.125 MLP 1.4%, RF 1.9%), RF in very nearby galaxies (0.025) and very far galaxies (0.775 and above). In the middle of the far group (0.425~0.725) the LR family is lowest but all are under 1%.

- The MLP structure and RF settings were not tuned.

**What I learned -** look bin by bin, not at one number. Even if the overall scores are similar, each model is good at different distances.

### Ensemble

- MLP and RF are good at different distances, so combining the two could be better than both. (average of predictions = VotingRegressor).

- **Prediction:** the average's typical error will be smaller than RF (0.016).

```python
galaxy_test['pred_ens'] = (galaxy_test['pred_mlp'] + galaxy_test['pred_rf']) / 2 # average of the two predictions per galaxy (the ratio was set before looking at the test set)
both = ((galaxy_test['dz_mlp'].abs() > 0.15) & (galaxy_test['dz_rf'].abs() > 0.15)).sum() # number of galaxies both models missed badly
```

- **Result:** the average has typical error 0.017, big misses 2.0%. Better than both only at 0.025 (4.6%) and 0.625 (0%). -\> a little worse than RF.

- **Hypothesis:** RF is a little more accurate, so mixing half and half pulls it toward MLP. Big misses staying the same is probably because the two models get the same galaxies wrong.

- **Check result:** MLP miss 120, RF miss 117, both 88. MLP also gets about 75% of the galaxies RF got wrong wrong.

- **Conclusion:** two models with completely different methods get the same galaxies wrong = most of the remaining big failures are not the model but the limit of the 6 photometric columns. Same as the conclusion of hypothesis 4 above.

## Conclusion

### Answer to the research question

**(1) Classification:** accuracy 94.1% with photometry alone. Galaxies are almost perfect (f1 = 0.973), and the most confused are quasars and stars. Quasars are often wrong when very near (z \< 0.5) and at z ≈ 2.75~3.0. Adding redshift gives 98.9%, but that is spectrum information leaking, so it is no use.

**(2) Galaxy redshift:** Random Forest was the best, the error of a typical galaxy is 1.6% of (1 + z), and badly missed galaxies are 2.0%.

| Model                | typical error | big misses |
|----------------------|---------------|------------|
| Linear Regression    | 0.031         | 4.5%       |
| Poly + Ridge (tuned) | 0.020         | 2.5%       |
| MLP                  | 0.019         | 2.0%       |
| Random Forest        | 0.016         | 2.0%       |
| MLP + RF average     | 0.017         | 2.0%       |

**Where it fails:** very nearby galaxies (z ≈ 0.025), between the two groups (z ≈ 0.225), very far galaxies (z \> 0.8).

**Why it fails:**

1.  **Distances with few training galaxies** (confirmed at z \> 0.85)

2.  **Galaxies whose color overlaps with galaxies at a different distance** (near blue galaxies, far blue galaxies, galaxies faint and blue for their distance)

3.  **The shape of the model:** LR is a straight line and cannot follow a curved relation, so it is pulled toward the mean (slope = 0.815). Fixing it with polynomial features closes more than half of the gap.

Among models that can follow a curved relation (RF, MLP), about 75% of the badly wrong galaxies are the same, so it is right to see the remaining failures as the limit of the 6 photometric columns themselves rather than the model.

### Limitations

- Used only one random sample of 50,000 and one training/test split (cross-validation only for tuning Poly + Ridge)

- RF and MLP were not tuned. The ensemble ratio was only tried half and half

- The shares in bins with about 100 galaxies (z \> 0.8) are shaken a lot by chance

- The SDSS spectroscopic sample is two groups picked by brightness, color, so the distribution may differ from ordinary galaxies without spectra

- Did not check why the colors of galaxies wrong at 0.225 look like far galaxies (photometric error? unusual galaxies?) and the 5 with psf_minus_model near 0

### Things I can possibly try next

- Get more columns like photometric error, galaxy size, dust-corrected magnitudes and put them in

- Also tune RF, MLP with cross-validation for a fairer comparison

- Also try classification with Softmax Regression and MLP, and combine them with VotingClassifier

- Train far galaxies and near galaxies separately
