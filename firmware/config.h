#ifndef CONFIG_H
#define CONFIG_H

// Your specific ATmega32A Crystal
#define F_CPU 11059200UL

// Serial Debugging Baud Rate
#define UART_BAUD 9600UL

// 1 second of audio at 8kHz
#define N_SAMPLES 8000U
#define SAMPLE_RATE 8000U

// The exact resting value of your LM358 amplifier
#define DC_BIAS 125

#endif