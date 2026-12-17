package com.brianlukonsolo.singlelayer_neural_network.app;

import com.brianlukonsolo.singlelayer_neural_network.app.Terminal.Style;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.io.UncheckedIOException;
import java.util.ArrayDeque;
import java.util.Arrays;
import java.util.Deque;
import java.util.Locale;

/**
 * Asks the user questions and reads their answers.
 *
 * <ul>
 *   <li>Every question can offer a suggested answer, shown in [brackets] and chosen by
 *       simply pressing Enter.</li>
 *   <li>Typos are caught: the user is told what was wrong and asked again.</li>
 *   <li>Several answers may be typed on one line, separated by spaces.</li>
 * </ul>
 */
final class ConsoleInput {

    /** Thrown when the input ends while a question still needs an answer. */
    static final class InputEndedException extends RuntimeException {
        private static final long serialVersionUID = 1L;

        InputEndedException() {
            super("The input ended before every question was answered.");
        }
    }

    private static final int LABEL_WIDTH = 36;
    private static final int SUGGESTION_WIDTH = 9;

    private final BufferedReader reader;
    private final PrintStream out;
    private final Terminal terminal;
    private final Deque<String> pendingAnswers = new ArrayDeque<>();

    ConsoleInput(InputStream in, PrintStream out, Terminal terminal) {
        this.reader = new BufferedReader(new InputStreamReader(in));
        this.out = out;
        this.terminal = terminal;
    }

    /** Asks for a number. Pressing Enter picks {@code suggestion}, if there is one. */
    double readNumber(String label, Double suggestion) {
        while (true) {
            String answer = ask(label, suggestion == null ? null : Numbers.plain(suggestion));
            if (answer == null || answer.isEmpty()) {
                if (suggestion != null) {
                    return suggestion;
                }
                if (answer == null) {
                    throw new InputEndedException();
                }
                complain("Please enter a number.");
                continue;
            }
            Double value = Numbers.parse(answer);
            if (value != null) {
                return value;
            }
            complain("'" + answer + "' is not a number. Please try again.");
        }
    }

    /**
     * Asks a yes/no question. "y", "yes" and "1" mean yes; "n", "no" and any other number mean no,
     * as in version 1 of this program.
     */
    boolean readYesNo(String label, boolean suggestion) {
        while (true) {
            String answer = ask(label, suggestion ? "Y/n" : "y/N");
            if (answer == null || answer.isEmpty()) {
                return suggestion;
            }
            String lower = answer.toLowerCase(Locale.ROOT);
            if (lower.equals("y") || lower.equals("yes") || lower.equals("1")) {
                return true;
            }
            if (lower.equals("n") || lower.equals("no") || Numbers.parse(lower) != null) {
                return false;
            }
            complain("Please answer y (yes) or n (no).");
        }
    }

    /** Asks for a whole number between {@code min} and {@code max}. */
    int readChoice(String label, int suggestion, int min, int max) {
        while (true) {
            double value = readNumber(label, (double) suggestion);
            if (value == Math.rint(value) && value >= min && value <= max) {
                return (int) value;
            }
            complain("Please enter a whole number from " + min + " to " + max + ".");
        }
    }

    /** Shows {@code message} and waits until the user presses Enter (or the input ends). */
    void waitForEnter(String message) {
        pendingAnswers.clear();
        out.print("  " + terminal.style(message, Style.BOLD) + " ");
        out.flush();
        readLine();
        if (terminal.echoesInput()) {
            out.println();
        }
    }

    // ---------------------------------------------------------------- internals

    /** Shows the prompt and returns the answer, trimmed; "" for a bare Enter; null at end of input. */
    private String ask(String label, String suggestion) {
        String marker = terminal.style(terminal.promptMarker(), Style.CYAN, Style.BOLD);
        String hint = suggestion == null ? "" : terminal.style("[" + suggestion + "]", Style.DIM);
        out.print("  " + marker + " " + Terminal.padRight(label, LABEL_WIDTH)
                + Terminal.padRight(hint, SUGGESTION_WIDTH) + " ");
        out.flush();

        boolean typedNow = pendingAnswers.isEmpty();
        String answer = nextAnswer();
        // Show the answer when nothing else will: piped input, or extra answers typed on an earlier line.
        if (terminal.echoesInput() || !typedNow) {
            out.println(answer == null ? "" : terminal.style(answer, Style.BOLD));
        }
        return answer;
    }

    private String nextAnswer() {
        if (pendingAnswers.isEmpty()) {
            String line = readLine();
            if (line == null) {
                return null;
            }
            String trimmed = line.trim();
            if (trimmed.isEmpty()) {
                return "";
            }
            pendingAnswers.addAll(Arrays.asList(trimmed.split("\\s+")));
        }
        return pendingAnswers.poll();
    }

    private String readLine() {
        try {
            return reader.readLine();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private void complain(String message) {
        pendingAnswers.clear();
        out.println("    " + terminal.style("! " + message, Style.YELLOW));
    }
}
