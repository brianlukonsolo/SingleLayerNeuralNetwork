package com.brianlukonsolo.singlelayer_neural_network.app;

import java.io.Console;
import java.io.PrintStream;
import java.lang.management.ManagementFactory;
import java.lang.reflect.Method;
import java.nio.charset.Charset;
import java.util.Locale;
import java.util.regex.Pattern;

/**
 * Knows what the console can display, and styles text to match.
 *
 * <p>Three things are worked out when the program starts:
 * <ul>
 *   <li><b>Colour.</b> ANSI colour codes are used only where they are known to work
 *       (terminals that support them, and IntelliJ IDEA's run window), or when {@code --color}
 *       is given. {@code --no-color}, or the {@code NO_COLOR} environment variable, turns
 *       colour off.</li>
 *   <li><b>Box drawing.</b> Tables use line-drawing characters when the console's character
 *       set has them, and plain ASCII ({@code + - |}) otherwise, or with {@code --ascii}.</li>
 *   <li><b>Echo.</b> When answers are piped in instead of typed, nothing shows them on screen,
 *       so the program prints them itself to keep the transcript readable.</li>
 * </ul>
 */
final class Terminal {

    /** Text styles, as ANSI "select graphic rendition" codes. */
    enum Style {
        BOLD(1), DIM(2), RED(31), GREEN(32), YELLOW(33), BLUE(34), MAGENTA(35), CYAN(36);

        private final int code;

        Style(int code) {
            this.code = code;
        }
    }

    /** The pieces used to draw boxes and tables: a line-drawing character and its ASCII stand-in. */
    enum Border {
        HORIZONTAL('\u2500', '-'),
        VERTICAL('\u2502', '|'),
        TOP_LEFT('\u250C', '+'),
        TOP_MIDDLE('\u252C', '+'),
        TOP_RIGHT('\u2510', '+'),
        MIDDLE_LEFT('\u251C', '+'),
        CROSS('\u253C', '+'),
        MIDDLE_RIGHT('\u2524', '+'),
        BOTTOM_LEFT('\u2514', '+'),
        BOTTOM_MIDDLE('\u2534', '+'),
        BOTTOM_RIGHT('\u2518', '+');

        private final char fancy;
        private final char plain;

        Border(char fancy, char plain) {
            this.fancy = fancy;
            this.plain = plain;
        }
    }

    /**
     * Every non-ASCII character the program may print. They exist in UTF-8 and in the classic
     * Windows console code pages (437 and 850), so they are switched on together or not at all.
     */
    private static final String FANCY_CHARACTERS =
            "\u2500\u2502\u250C\u252C\u2510\u251C\u253C\u2524\u2514\u2534\u2518\u2588\u2591\u25A0\u00B7\u00BB\u00B1";

    private static final Pattern ANSI_CODE = Pattern.compile("\u001B\\[[0-9;]*m");

    private final boolean color;
    private final boolean fancy;
    private final boolean arrows;
    private final boolean echoInput;

    Terminal(boolean color, boolean fancy, boolean arrows, boolean echoInput) {
        this.color = color;
        this.fancy = fancy;
        this.arrows = arrows;
        this.echoInput = echoInput;
    }

    /** Works out what the current console supports, honouring the command-line flags. */
    static Terminal detect(boolean forceColor, boolean forceNoColor, boolean asciiOnly) {
        boolean intelliJ = runningInIntelliJ();
        boolean interactive = isInteractiveTerminal();
        Charset charset = outputCharset();

        boolean fancy = !asciiOnly && canEncode(charset, FANCY_CHARACTERS);
        boolean arrows = fancy && canEncode(charset, "\u2192");
        boolean color = !forceNoColor && (forceColor || (System.getenv("NO_COLOR") == null
                && (intelliJ || (interactive && terminalUnderstandsColor()))));
        boolean echoInput = !interactive && !intelliJ;
        return new Terminal(color, fancy, arrows, echoInput);
    }

    // ---------------------------------------------------------------- styling

    /** Wraps {@code text} in colour codes, or returns it unchanged when colour is off. */
    String style(String text, Style... styles) {
        if (!color || styles.length == 0 || text.isEmpty()) {
            return text;
        }
        StringBuilder codes = new StringBuilder("\u001B[");
        for (int i = 0; i < styles.length; i++) {
            codes.append(i == 0 ? "" : ";").append(styles[i].code);
        }
        return codes.append('m').append(text).append("\u001B[0m").toString();
    }

    /** How many columns {@code text} takes on screen, ignoring colour codes. */
    static int visibleLength(String text) {
        return ANSI_CODE.matcher(text).replaceAll("").length();
    }

    static String padRight(String text, int width) {
        return text + repeat(" ", width - visibleLength(text));
    }

    static String padLeft(String text, int width) {
        return repeat(" ", width - visibleLength(text)) + text;
    }

    static String repeat(String text, int times) {
        StringBuilder repeated = new StringBuilder();
        for (int i = 0; i < times; i++) {
            repeated.append(text);
        }
        return repeated.toString();
    }

    // ---------------------------------------------------------------- characters

    String border(Border piece) {
        return String.valueOf(fancy ? piece.fancy : piece.plain);
    }

    String arrow() {
        return arrows ? "\u2192" : "->";
    }

    String barFilled() {
        return fancy ? "\u2588" : "#";
    }

    String barEmpty() {
        return fancy ? "\u2591" : ".";
    }

    String bullet() {
        return fancy ? "\u25A0" : "*";
    }

    String separator() {
        return fancy ? "\u00B7" : "|";
    }

    String promptMarker() {
        return fancy ? "\u00BB" : ">";
    }

    String plusMinus() {
        return fancy ? "\u00B1" : "+/-";
    }

    /** True when typed answers don't appear on screen by themselves (e.g. piped input). */
    boolean echoesInput() {
        return echoInput;
    }

    // ---------------------------------------------------------------- detection

    /** IntelliJ IDEA starts programs with its idea_rt.jar helper; its run window understands colour. */
    private static boolean runningInIntelliJ() {
        if (System.getProperty("java.class.path", "").contains("idea_rt")) {
            return true;
        }
        try {
            for (String argument : ManagementFactory.getRuntimeMXBean().getInputArguments()) {
                if (argument.contains("idea_rt")) {
                    return true;
                }
            }
        } catch (RuntimeException | LinkageError unavailable) {
            // Management API missing (e.g. a trimmed-down runtime): assume we're not in IntelliJ.
        }
        return false;
    }

    /** True when both the keyboard and the screen are a real terminal (not a file or pipe). */
    private static boolean isInteractiveTerminal() {
        Console console = System.console();
        if (console == null) {
            return false;
        }
        try {
            // Java 22+ returns a Console even when redirected; isTerminal() tells the difference.
            Method isTerminal = Console.class.getMethod("isTerminal");
            return Boolean.TRUE.equals(isTerminal.invoke(console));
        } catch (ReflectiveOperationException olderJava) {
            return true; // Up to Java 21, System.console() exists only for a real terminal.
        }
    }

    /** Older Windows console windows show colour codes as junk, so only trust hosts known to handle them. */
    private static boolean terminalUnderstandsColor() {
        String term = System.getenv("TERM");
        if ("dumb".equals(term)) {
            return false;
        }
        if (!System.getProperty("os.name", "").toLowerCase(Locale.ROOT).startsWith("windows")) {
            return true;
        }
        return System.getenv("WT_SESSION") != null          // Windows Terminal
                || System.getenv("TERM_PROGRAM") != null    // e.g. the VS Code terminal
                || term != null                             // e.g. Git Bash (mintty)
                || System.getenv("ANSICON") != null
                || "ON".equalsIgnoreCase(System.getenv("ConEmuANSI"));
    }

    /** The character set System.out writes in. */
    private static Charset outputCharset() {
        try {
            // Java 18+ can tell us directly.
            return (Charset) PrintStream.class.getMethod("charset").invoke(System.out);
        } catch (ReflectiveOperationException olderJava) {
            // Java 8-17: the console's code page, or the platform default when redirected.
            String name = System.getProperty("sun.stdout.encoding", System.getProperty("file.encoding", ""));
            try {
                return Charset.forName(name);
            } catch (IllegalArgumentException unknown) {
                return Charset.defaultCharset();
            }
        }
    }

    private static boolean canEncode(Charset charset, String text) {
        return charset.canEncode() && charset.newEncoder().canEncode(text);
    }
}
