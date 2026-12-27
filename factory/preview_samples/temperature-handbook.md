# Temperature handbook

A long sample document: headings, tables, code and formulas.

1. Scales and zero points
2. Fahrenheit in the kitchen
3. Back from Fahrenheit
4. Rankine for completeness
5. Rounding readings
6. Averaging a series
7. Spread of a series
8. Linear calibration
9. Dew point estimate
10. Heating water
11. Cooling over time
12. Mixing two baths

## 1. Scales and zero points

This chapter of the made-up handbook is about scales and zero points. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ K = C + 273.15 $, written out on its own line:

$$
K = C + 273.15
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def celsius_to_kelvin(*values):
    """Illustrates chapter 1: c + 273.15"""
    return c + 273.15
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 101 | -8 °C | 17.6 °F | checked |
| 102 | 4 °C | 39.2 °F | checked |
| 103 | 16 °C | 60.8 °F | open |
| 104 | 28 °C | 82.4 °F | checked |
| 105 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 1: a reading is only as good as the sensor that took it.

## 2. Fahrenheit in the kitchen

This chapter of the made-up handbook is about fahrenheit in the kitchen. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ F = \frac{9}{5} C + 32 $, written out on its own line:

$$
F = \frac{9}{5} C + 32
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def celsius_to_fahrenheit(*values):
    """Illustrates chapter 2: c * 9 / 5 + 32"""
    return c * 9 / 5 + 32
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 201 | -8 °C | 17.6 °F | checked |
| 202 | 4 °C | 39.2 °F | checked |
| 203 | 16 °C | 60.8 °F | open |
| 204 | 28 °C | 82.4 °F | checked |
| 205 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 2: a reading is only as good as the sensor that took it.

## 3. Back from Fahrenheit

This chapter of the made-up handbook is about back from fahrenheit. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ C = \frac{5}{9} (F - 32) $, written out on its own line:

$$
C = \frac{5}{9} (F - 32)
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def fahrenheit_to_celsius(*values):
    """Illustrates chapter 3: (f - 32) * 5 / 9"""
    return (f - 32) * 5 / 9
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 301 | -8 °C | 17.6 °F | checked |
| 302 | 4 °C | 39.2 °F | checked |
| 303 | 16 °C | 60.8 °F | open |
| 304 | 28 °C | 82.4 °F | checked |
| 305 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 3: a reading is only as good as the sensor that took it.

## 4. Rankine for completeness

This chapter of the made-up handbook is about rankine for completeness. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ R = \frac{9}{5} (C + 273.15) $, written out on its own line:

$$
R = \frac{9}{5} (C + 273.15)
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def celsius_to_rankine(*values):
    """Illustrates chapter 4: (c + 273.15) * 9 / 5"""
    return (c + 273.15) * 9 / 5
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 401 | -8 °C | 17.6 °F | checked |
| 402 | 4 °C | 39.2 °F | checked |
| 403 | 16 °C | 60.8 °F | open |
| 404 | 28 °C | 82.4 °F | checked |
| 405 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 4: a reading is only as good as the sensor that took it.

## 5. Rounding readings

This chapter of the made-up handbook is about rounding readings. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ r = \frac{\lfloor 10 t + 0.5 \rfloor}{10} $, written out on its own line:

$$
r = \frac{\lfloor 10 t + 0.5 \rfloor}{10}
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def round_reading(*values):
    """Illustrates chapter 5: int(t * 10 + 0.5) / 10"""
    return int(t * 10 + 0.5) / 10
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 501 | -8 °C | 17.6 °F | checked |
| 502 | 4 °C | 39.2 °F | checked |
| 503 | 16 °C | 60.8 °F | open |
| 504 | 28 °C | 82.4 °F | checked |
| 505 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 5: a reading is only as good as the sensor that took it.

## 6. Averaging a series

This chapter of the made-up handbook is about averaging a series. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ \bar{t} = \frac{1}{n} \sum_{i=1}^{n} t_i $, written out on its own line:

$$
\bar{t} = \frac{1}{n} \sum_{i=1}^{n} t_i
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def mean_temperature(*values):
    """Illustrates chapter 6: sum(ts) / len(ts)"""
    return sum(ts) / len(ts)
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 601 | -8 °C | 17.6 °F | checked |
| 602 | 4 °C | 39.2 °F | checked |
| 603 | 16 °C | 60.8 °F | open |
| 604 | 28 °C | 82.4 °F | checked |
| 605 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 6: a reading is only as good as the sensor that took it.

## 7. Spread of a series

This chapter of the made-up handbook is about spread of a series. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ \Delta t = \max_i t_i - \min_i t_i $, written out on its own line:

$$
\Delta t = \max_i t_i - \min_i t_i
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def temperature_range(*values):
    """Illustrates chapter 7: max(ts) - min(ts)"""
    return max(ts) - min(ts)
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 701 | -8 °C | 17.6 °F | checked |
| 702 | 4 °C | 39.2 °F | checked |
| 703 | 16 °C | 60.8 °F | open |
| 704 | 28 °C | 82.4 °F | checked |
| 705 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 7: a reading is only as good as the sensor that took it.

## 8. Linear calibration

This chapter of the made-up handbook is about linear calibration. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ t' = t - (a + b t) $, written out on its own line:

$$
t' = t - (a + b t)
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def calibrate(*values):
    """Illustrates chapter 8: t - (a + b * t)"""
    return t - (a + b * t)
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 801 | -8 °C | 17.6 °F | checked |
| 802 | 4 °C | 39.2 °F | checked |
| 803 | 16 °C | 60.8 °F | open |
| 804 | 28 °C | 82.4 °F | checked |
| 805 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 8: a reading is only as good as the sensor that took it.

## 9. Dew point estimate

This chapter of the made-up handbook is about dew point estimate. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ T_d \approx T - \frac{100 - H}{5} $, written out on its own line:

$$
T_d \approx T - \frac{100 - H}{5}
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def dew_point(*values):
    """Illustrates chapter 9: t - (100 - h) / 5"""
    return t - (100 - h) / 5
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 901 | -8 °C | 17.6 °F | checked |
| 902 | 4 °C | 39.2 °F | checked |
| 903 | 16 °C | 60.8 °F | open |
| 904 | 28 °C | 82.4 °F | checked |
| 905 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 9: a reading is only as good as the sensor that took it.

## 10. Heating water

This chapter of the made-up handbook is about heating water. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ Q = m \, c \, \Delta T $, written out on its own line:

$$
Q = m \, c \, \Delta T
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def heating_energy(*values):
    """Illustrates chapter 10: mass * 4186 * delta"""
    return mass * 4186 * delta
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 1001 | -8 °C | 17.6 °F | checked |
| 1002 | 4 °C | 39.2 °F | checked |
| 1003 | 16 °C | 60.8 °F | open |
| 1004 | 28 °C | 82.4 °F | checked |
| 1005 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 10: a reading is only as good as the sensor that took it.

## 11. Cooling over time

This chapter of the made-up handbook is about cooling over time. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ T(t) = T_a + (T_0 - T_a) e^{-kt} $, written out on its own line:

$$
T(t) = T_a + (T_0 - T_a) e^{-kt}
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def cooled_temperature(*values):
    """Illustrates chapter 11: ta + (t0 - ta) * exp(-k * t)"""
    return ta + (t0 - ta) * exp(-k * t)
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 1101 | -8 °C | 17.6 °F | checked |
| 1102 | 4 °C | 39.2 °F | checked |
| 1103 | 16 °C | 60.8 °F | open |
| 1104 | 28 °C | 82.4 °F | checked |
| 1105 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 11: a reading is only as good as the sensor that took it.

## 12. Mixing two baths

This chapter of the made-up handbook is about mixing two baths. It explains the rule, shows it in code and lists a few
sample readings, so that the document is long enough to scroll through.

### The rule

The rule used here is $ T = \frac{m_1 T_1 + m_2 T_2}{m_1 + m_2} $, written out on its own line:

$$
T = \frac{m_1 T_1 + m_2 T_2}{m_1 + m_2}
$$

Keep the units in mind: a value without its unit is the most common source of mistakes. Convert once, at the edge of a
program, and work in one unit inside it.

### In code

```python
def mixed_temperature(*values):
    """Illustrates chapter 12: (m1 * t1 + m2 * t2) / (m1 + m2)"""
    return (m1 * t1 + m2 * t2) / (m1 + m2)
```

### Sample readings

| Reading | Celsius | Fahrenheit | State |
| --- | --- | --- | --- |
| 1201 | -8 °C | 17.6 °F | checked |
| 1202 | 4 °C | 39.2 °F | checked |
| 1203 | 16 °C | 60.8 °F | open |
| 1204 | 28 °C | 82.4 °F | checked |
| 1205 | 40 °C | 104.0 °F | checked |

### Checklist

- [x] State the unit of every input
- [ ] Test the value at zero
- [ ] Test a negative value

> Note 12: a reading is only as good as the sensor that took it.
