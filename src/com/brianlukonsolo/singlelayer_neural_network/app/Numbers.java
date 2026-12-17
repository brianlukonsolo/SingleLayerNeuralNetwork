package com.brianlukonsolo.singlelayer_neural_network.app;

import java.math.BigDecimal;
import java.text.NumberFormat;
import java.text.ParsePosition;
import java.util.Locale;

/**
 * Reading and writing numbers.
 *
 * <p>Output always uses a dot as the decimal separator, so logs look the same everywhere.
 * Input accepts a dot, or the decimal separator of the user's own language (e.g. "0,5").
 */
final class Numbers {

    private Numbers() {
        // Static helpers only.
    }

    /** Parses {@code text} as an ordinary (finite) number, or returns null if it isn't one. */
    static Double parse(String text) {
        String trimmed = text.trim();
        Double value = null;
        try {
            value = Double.valueOf(trimmed);
        } catch (NumberFormatException notDotDecimal) {
            NumberFormat localFormat = NumberFormat.getInstance();
            localFormat.setGroupingUsed(false);
            ParsePosition position = new ParsePosition(0);
            Number parsed = localFormat.parse(trimmed, position);
            if (parsed != null && position.getIndex() == trimmed.length()) {
                value = parsed.doubleValue();
            }
        }
        return value != null && !value.isNaN() && !value.isInfinite() ? value : null;
    }

    /** The shortest exact form: 0.05, 10000, 40.5. */
    static String plain(double value) {
        return BigDecimal.valueOf(value).stripTrailingZeros().toPlainString();
    }

    /** A fixed number of decimal places: fixed(0.5, 6) is "0.500000". */
    static String fixed(double value, int decimals) {
        return String.format(Locale.ROOT, "%." + decimals + "f", value);
    }

    /** Like {@link #fixed}, but always with a sign: "+0.093027", "-2.327765". */
    static String signed(double value, int decimals) {
        return String.format(Locale.ROOT, "%+." + decimals + "f", value);
    }

    /** Scientific notation with four decimals: "2.9837e-01". */
    static String scientific(double value) {
        return String.format(Locale.ROOT, "%.4e", value);
    }

    /** A list of numbers: "[0.050000, 0.100000]". */
    static String vector(double[] values, int decimals) {
        StringBuilder text = new StringBuilder("[");
        for (int i = 0; i < values.length; i++) {
            text.append(i == 0 ? "" : ", ").append(fixed(values[i], decimals));
        }
        return text.append(']').toString();
    }

    /** Like {@link #vector}, but in the shortest exact form: "[0.05, 0.1]". */
    static String plainVector(double[] values) {
        StringBuilder text = new StringBuilder("[");
        for (int i = 0; i < values.length; i++) {
            text.append(i == 0 ? "" : ", ").append(plain(values[i]));
        }
        return text.append(']').toString();
    }
}
