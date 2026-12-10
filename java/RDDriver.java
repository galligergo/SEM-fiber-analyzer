package de.biomedical_imaging.ij.steger;

// Batch driver for the Fiji "Ridge Detection" plugin (ij-ridgedetection 1.4.1).
// Calls the plugin's own LineDetector (Steger 1998) and writes every centre-line point and every
// junction to CSV.
//
// Usage: RDDriver image out_prefix sigma lower upper min_length crop_rows
//   Only rows 0..crop_rows-1 are analysed (the SEM info banner below is cut off).
//   Bright lines, position correction, width estimation and line extension ON, overlap NONE.
// Output: out_prefix_points.csv, out_prefix_junctions.csv

import ij.IJ;
import ij.ImagePlus;
import ij.process.ImageProcessor;
import java.io.PrintWriter;
import java.util.Locale;

public class RDDriver {
    public static void main(String[] a) throws Exception {
        String img = a[0], out = a[1];
        double sigma = Double.parseDouble(a[2]), lower = Double.parseDouble(a[3]),
               upper = Double.parseDouble(a[4]), minLen = Double.parseDouble(a[5]);
        int cropRows = Integer.parseInt(a[6]);

        ImagePlus imp = IJ.openImage(img);
        ImageProcessor ip = imp.getProcessor();
        ip.setRoi(0, 0, ip.getWidth(), cropRows);
        ip = ip.crop().convertToByte(true);

        LineDetector d = new LineDetector();
        // detectLines(ip, sigma, upper, lower, minLength, maxLength, isDarkLine,
        //             doCorrectPosition, doEstimateWidth, doExtendLine, overlapOption)
        Lines lines = d.detectLines(ip, sigma, upper, lower, minLen, 0.0, false,
                                    true, true, true, OverlapOption.NONE);

        try (PrintWriter w = new PrintWriter(out + "_points.csv")) {
            w.println("contour,pos,x,y,width_l,width_r,response,intensity,asymmetry,angle,cls,length");
            for (Line l : lines) {
                float[] x = l.getXCoordinates(), y = l.getYCoordinates(),
                        wl = l.getLineWidthL(), wr = l.getLineWidthR(), r = l.getResponse(),
                        in = l.getIntensity(), as = l.getAsymmetry(), an = l.getAngle();
                double len = l.estimateLength();
                for (int i = 0; i < l.getNumber(); i++) {
                    w.printf(Locale.US, "%d,%d,%.3f,%.3f,%.3f,%.3f,%.4f,%.3f,%.4f,%.4f,%s,%.2f%n",
                        l.getID(), i, x[i], y[i], at(wl, i), at(wr, i), at(r, i), at(in, i),
                        at(as, i), at(an, i), l.getContourClass(), len);
                }
            }
        }
        try (PrintWriter w = new PrintWriter(out + "_junctions.csv")) {
            w.println("c1,c2,x,y");
            for (Junction j : d.getJunctions()) {
                w.printf(Locale.US, "%d,%d,%.3f,%.3f%n",
                    j.getLine1() == null ? -1 : j.getLine1().getID(),
                    j.getLine2() == null ? -1 : j.getLine2().getID(), j.getX(), j.getY());
            }
        }
        System.out.println("lines=" + lines.size() + " junctions=" + d.getJunctions().size());
    }

    private static float at(float[] v, int i) {
        return v == null ? Float.NaN : v[i];
    }
}
