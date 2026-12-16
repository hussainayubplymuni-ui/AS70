/*
 * Assessment 2 - Question 1
 *
 * This program smooths 24 grayscale images (a0.pgm to a23.pgm).
 * it reads each image from input_images, blurs it with a 3x3 mean
 * filter and saves the result in output_images.
 *
 * Part A: edge pixels are also smoothed. Any neighbour outside the
 *         image counts as 0.
 * Part B: a loop goes through all 24 images. Memory for each image
 *         is made with malloc and freed before the next one.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#define NUM_IMAGES 24

#define INPUT_FOLDER  "input_images"
#define OUTPUT_FOLDER "output_images"
#define BASE_NAME     "a"

static int read_pgm_token(FILE *file, char *token, size_t token_size)
{
    int ch;
    size_t length = 0;

    /* Skip whitespace and comments before the next token. */
    while ((ch = fgetc(file)) != EOF) {
        if (isspace((unsigned char)ch)) {
            continue;
        }
        if (ch == '#') {
            while ((ch = fgetc(file)) != EOF && ch != '\n') {
                /* Skip comment text. */
            }
            continue;
        }
        break;
    }

    if (ch == EOF) {
        return 0;
    }

    do {
        if (length + 1 < token_size) {
            token[length++] = (char)ch;
        }
        ch = fgetc(file);
    } while (ch != EOF && !isspace((unsigned char)ch) && ch != '#');

    /* Handle CRLF after a header token in a P5 file. */
    if (ch == '\r') {
        int next = fgetc(file);
        if (next != '\n' && next != EOF) {
            ungetc(next, file);
        }
    } else if (ch == '#') {
        while ((ch = fgetc(file)) != EOF && ch != '\n') {
            /* Skip comment text. */
        }
    }

    token[length] = '\0';
    return 1;
}

/*
 * Reads a PGM image. The input buffer is allocated here, once the width and
 * height are known, so each image gets a buffer of exactly the right size.
 * On success *image points to the pixels and the caller must free it.
 */
static int read_image(const char *filename, unsigned char **image,
                      int *width, int *height)
{
    FILE *file = fopen(filename, "rb");
    char token[64];
    int max_value;
    int is_ascii_pgm;
    size_t pixel_count;
    unsigned char *pixels;

    *image = NULL;

    if (file == NULL) {
        fprintf(stderr, "Could not open input file: %s\n", filename);
        return 0;
    }

    if (!read_pgm_token(file, token, sizeof(token)) ||
        (strcmp(token, "P2") != 0 && strcmp(token, "P5") != 0)) {
        fprintf(stderr, "Unsupported image format in %s (expected P2 or P5 PGM).\n",
                filename);
        fclose(file);
        return 0;
    }

    is_ascii_pgm = (strcmp(token, "P2") == 0);

    if (!read_pgm_token(file, token, sizeof(token))) {
        fclose(file);
        return 0;
    }
    *width = atoi(token);

    if (!read_pgm_token(file, token, sizeof(token))) {
        fclose(file);
        return 0;
    }
    *height = atoi(token);

    if (!read_pgm_token(file, token, sizeof(token))) {
        fclose(file);
        return 0;
    }
    max_value = atoi(token);

    if (*width <= 0 || *height <= 0 || max_value <= 0 || max_value > 255) {
        fprintf(stderr, "Image dimensions or pixel range are not supported: %s\n",
                filename);
        fclose(file);
        return 0;
    }

    pixel_count = (size_t)(*width) * (size_t)(*height);

    /* Dynamic allocation sized for the current image. */
    pixels = (unsigned char *)malloc(pixel_count);
    if (pixels == NULL) {
        fprintf(stderr, "Could not allocate memory for %s\n", filename);
        fclose(file);
        return 0;
    }

    if (is_ascii_pgm) {
        for (size_t i = 0; i < pixel_count; i++) {
            if (!read_pgm_token(file, token, sizeof(token))) {
                fprintf(stderr, "Unexpected end of image data: %s\n", filename);
                free(pixels);
                fclose(file);
                return 0;
            }
            pixels[i] = (unsigned char)atoi(token);
        }
    } else {
        if (fread(pixels, sizeof(unsigned char), pixel_count, file) != pixel_count) {
            fprintf(stderr, "Could not read all image data: %s\n", filename);
            free(pixels);
            fclose(file);
            return 0;
        }
    }

    fclose(file);
    *image = pixels;
    return 1;
}

static int write_image(const char *filename, const unsigned char *output_image,
                       int width, int height)
{
    FILE *file = fopen(filename, "w");

    if (file == NULL) {
        fprintf(stderr, "Could not open output file: %s\n", filename);
        return 0;
    }

    fprintf(file, "P2\n%d %d\n255\n", width, height);

    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            fprintf(file, "%u ",
                    (unsigned int)output_image[row * width + col]);
        }
        fputc('\n', file);
    }

    fclose(file);
    return 1;
}

/* Question 1A: applies a 3 x 3 mean filter to every pixel, including the
   border pixels. Neighbours outside the image are treated as 0 and the
   sum is always divided by 9. */
static void smooth_image(const unsigned char *input_image,
                         unsigned char *output_image,
                         int width, int height)
{
    for (int row = 0; row < height; row++) {
        for (int col = 0; col < width; col++) {
            int sum = 0;

            for (int row_offset = -1; row_offset <= 1; row_offset++) {
                for (int col_offset = -1; col_offset <= 1; col_offset++) {
                    int neighbour_row = row + row_offset;
                    int neighbour_col = col + col_offset;
                    int pixel_value = 0;

                    if (neighbour_row >= 0 && neighbour_row < height) {
                        if (neighbour_col >= 0 && neighbour_col < width) {
                            pixel_value = input_image[neighbour_row * width
                                                      + neighbour_col];
                        }
                    }

                    sum = sum + pixel_value;
                }
            }

            output_image[row * width + col] = (unsigned char)(sum / 9);
        }
    }
}

/* Reads, smooths and writes one image, then frees its buffers. */
static int process_image(int index)
{
    char input_file[256];
    char output_file[256];
    unsigned char *input_image = NULL;
    unsigned char *output_image = NULL;
    int width;
    int height;

    sprintf(input_file, "%s/%s%d.pgm", INPUT_FOLDER, BASE_NAME, index);
    sprintf(output_file, "%s/%s%d.pgm", OUTPUT_FOLDER, BASE_NAME, index);

    if (!read_image(input_file, &input_image, &width, &height)) {
        return 0;
    }

    output_image = (unsigned char *)malloc((size_t)width * (size_t)height);
    if (output_image == NULL) {
        fprintf(stderr, "Could not allocate output memory for %s\n", input_file);
        free(input_image);
        return 0;
    }

    smooth_image(input_image, output_image, width, height);

    if (!write_image(output_file, output_image, width, height)) {
        free(input_image);
        free(output_image);
        return 0;
    }

    printf("Processed %s and wrote %s (%d x %d).\n",
           input_file, output_file, width, height);


    /* free the memory before going to  next     image */
    free(input_image);
    free(output_image);
    return 1;
}

int main(void)
{
    int processed = 0;

    for (int index = 0; index < NUM_IMAGES; index++) {
        if (process_image(index)) {
            processed++;
        }
    }

    printf("%d of %d images processed.\n", processed, NUM_IMAGES);

    return (processed == NUM_IMAGES) ? EXIT_SUCCESS : EXIT_FAILURE;
}
