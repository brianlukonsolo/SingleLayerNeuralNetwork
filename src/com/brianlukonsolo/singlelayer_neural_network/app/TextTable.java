package com.brianlukonsolo.singlelayer_neural_network.app;

import com.brianlukonsolo.singlelayer_neural_network.app.Terminal.Border;
import com.brianlukonsolo.singlelayer_neural_network.app.Terminal.Style;

import java.util.ArrayList;
import java.util.List;

/**
 * Draws a bordered table, either all at once ({@link #render}) or one line at a time, which
 * lets the training log print each epoch's row as soon as it is ready.
 */
final class TextTable {

    enum Align { LEFT, RIGHT }

    private final Terminal terminal;
    private final String[] headers;
    private final Align[] alignment;
    private final int[] widths;

    /**
     * @param headers   the column titles
     * @param alignment how to line up each column's contents
     * @param widths    the minimum width of each column; never narrower than its title
     */
    TextTable(Terminal terminal, String[] headers, Align[] alignment, int[] widths) {
        this.terminal = terminal;
        this.headers = headers.clone();
        this.alignment = alignment.clone();
        this.widths = widths.clone();
        for (int column = 0; column < headers.length; column++) {
            this.widths[column] = Math.max(this.widths[column], Terminal.visibleLength(headers[column]));
        }
    }

    /** A table whose columns are just wide enough for the given rows. */
    static TextTable fitting(Terminal terminal, String[] headers, Align[] alignment, List<String[]> rows) {
        int[] widths = new int[headers.length];
        for (String[] row : rows) {
            for (int column = 0; column < row.length; column++) {
                widths[column] = Math.max(widths[column], Terminal.visibleLength(row[column]));
            }
        }
        return new TextTable(terminal, headers, alignment, widths);
    }

    /** Every line of the table: borders, header and rows. */
    List<String> render(List<String[]> rows) {
        List<String> lines = new ArrayList<>();
        lines.add(top());
        lines.add(header());
        lines.add(divider());
        for (String[] row : rows) {
            lines.add(row(row));
        }
        lines.add(bottom());
        return lines;
    }

    String top() {
        return rule(Border.TOP_LEFT, Border.TOP_MIDDLE, Border.TOP_RIGHT);
    }

    String header() {
        String[] titles = new String[headers.length];
        for (int column = 0; column < headers.length; column++) {
            titles[column] = terminal.style(headers[column], Style.BOLD);
        }
        return row(titles);
    }

    String divider() {
        return rule(Border.MIDDLE_LEFT, Border.CROSS, Border.MIDDLE_RIGHT);
    }

    String bottom() {
        return rule(Border.BOTTOM_LEFT, Border.BOTTOM_MIDDLE, Border.BOTTOM_RIGHT);
    }

    String row(String... cells) {
        String edge = terminal.style(terminal.border(Border.VERTICAL), Style.DIM);
        StringBuilder line = new StringBuilder(edge);
        for (int column = 0; column < widths.length; column++) {
            String cell = column < cells.length ? cells[column] : "";
            String aligned = alignment[column] == Align.RIGHT
                    ? Terminal.padLeft(cell, widths[column])
                    : Terminal.padRight(cell, widths[column]);
            line.append(' ').append(aligned).append(' ').append(edge);
        }
        return line.toString();
    }

    private String rule(Border left, Border middle, Border right) {
        String horizontal = terminal.border(Border.HORIZONTAL);
        StringBuilder line = new StringBuilder(terminal.border(left));
        for (int column = 0; column < widths.length; column++) {
            line.append(Terminal.repeat(horizontal, widths[column] + 2));
            line.append(terminal.border(column == widths.length - 1 ? right : middle));
        }
        return terminal.style(line.toString(), Style.DIM);
    }
}
