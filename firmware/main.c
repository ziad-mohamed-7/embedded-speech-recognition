#include "config.h"
#include <avr/io.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <util/delay.h>
#include <avr/pgmspace.h>

#include "uart_simple.h"
#include "sram.h"
#include "lcd.h"
#include "templates.h"

// --- Shift Register Definitions ---
#define DATA_PIN  PA4
#define CLOCK_PIN PA5
#define LATCH_PIN PA6

static void system_init(void) {
    sram_init();
    uart_init_simple(); 
    
    // NEW: Force UART Receiver ON so we can listen for "start"
    UCSRB |= (1 << RXEN); 

    lcd_init_custom();

    DDRD &= ~(1 << PD7);
    PORTD |= (1 << PD7);

    DDRA |= (1 << DATA_PIN) | (1 << CLOCK_PIN) | (1 << LATCH_PIN);
    PORTA &= ~((1 << CLOCK_PIN) | (1 << LATCH_PIN));

    ADMUX = (1 << REFS0) | (1 << ADLAR);
    ADCSRA = (1 << ADEN) | (1 << ADPS2) | (1 << ADPS1); 
    
    for (uint8_t i = 0; i < 4; i++) {
        ADCSRA |= (1 << ADSC); 
        while (ADCSRA & (1 << ADSC)); 
        (void)ADCH; 
    }

    TCCR1A = 0x00;
    TCCR1B = (1 << WGM12) | (1 << CS11); 
    OCR1A = 172; 
}

static inline void wait_timer1_tick(void) {
    while ((TIFR & (1 << OCF1A)) == 0) {}
    TIFR |= (1 << OCF1A);
}

static void ShiftOut(uint8_t data) {
    for (uint8_t i = 0; i < 8; i++) {
        if (data & (1 << (7 - i))) PORTA |= (1 << DATA_PIN);
        else PORTA &= ~(1 << DATA_PIN);
        
        PORTA |= (1 << CLOCK_PIN); 
        PORTA &= ~(1 << CLOCK_PIN);
    }
    PORTA |= (1 << LATCH_PIN); 
    PORTA &= ~(1 << LATCH_PIN);
}

int main(void) {
    system_init();
    
    while (1) {
        while (!(PIND & (1 << PD7))) {} 
        _delay_ms(50); 

        // --- 1. IDLE STATE ---
        ShiftOut(0x00); 
        
        lcd_clear();
        lcd_goto(0, 0);
        lcd_print("System Ready");
        lcd_goto(1, 0);
        lcd_print("Btn or 'start'");
        
        uart_puts("\nSystem Ready. Press Button (PD7) or send 'start' to Record...\n");

        // --- DUAL TRIGGER LOGIC ---
        uint8_t trigger_source = 0; // 0 = None, 1 = Button, 2 = UART
        uint8_t match_idx = 0;
        const char target_word[] = "start";

        // Flush any leftover garbage out of the UART Receiver before waiting
        while (UCSRA & (1 << RXC)) {
            volatile char dummy = UDR; 
            (void)dummy;
        }

        // Loop indefinitely until a trigger is found
        while (trigger_source == 0) {
            
            // 1. Check Physical Button
            if (!(PIND & (1 << PD7))) {
                trigger_source = 1;
            }
            
            // 2. Check UART Non-Blocking
            if (UCSRA & (1 << RXC)) {
                char c = UDR;
                // Does the character match the next letter in "start"?
                if (c == target_word[match_idx]) {
                    match_idx++;
                    if (match_idx == 5) { // Matched all 5 letters
                        trigger_source = 2; 
                    }
                } else {
                    match_idx = 0; // Wrong letter, reset
                    if (c == target_word[0]) match_idx = 1; // Catch overlapping "sstart"
                }
            }
        } 
        
        // Handle Trigger Specifics
        if (trigger_source == 1) {
            _delay_ms(50); // Immediate recording (just simple button debounce)
        } else if (trigger_source == 2) {
            uart_puts("UART command recognized. Recording in 2 seconds...\n");
            lcd_clear();
            lcd_goto(0, 0);
            lcd_print("UART Triggered");
            lcd_goto(1, 0);
            lcd_print("Wait 2 secs...");
            
            // Delay exactly 2 seconds
            for(uint8_t i = 0; i < 2; i++) {
                _delay_ms(1000);
            }
        }
        
        // --- 2. RECORDING STATE ---
        lcd_clear();
        lcd_goto(0, 0);
        lcd_print("Recording...");
        uart_puts("Recording...\n");

        TCNT1 = 0;
        TIFR |= (1 << OCF1A);
        
        for (uint16_t i = 0; i < N_SAMPLES; i++) {
            wait_timer1_tick();
            
            ADCSRA |= (1 << ADSC);
            while (ADCSRA & (1 << ADSC)); 
            
            sram_write(i, ADCH);
        }

        // --- 3. PROCESSING STATE ---
        lcd_clear();
        lcd_goto(0, 0);
        lcd_print("Processing...");
        uart_puts("Done. Processing...\n");

        uint32_t dc_sum = 0;
        for (uint16_t i = 0; i < N_SAMPLES; i++) {
            dc_sum += sram_read(i);
        }
        uint8_t dynamic_dc = (uint8_t)(dc_sum / N_SAMPLES);
        
        char num_buf[10];
        uart_puts("True Center found at: ");
        itoa(dynamic_dc, num_buf, 10);
        uart_puts(num_buf);
        uart_nl();

        uint32_t sum_energy = 0;
        uint16_t zcr_count = 0;
        
        int8_t current_sign = 1;
        int8_t prev_sign = 1;

        for (uint16_t i = 0; i < N_SAMPLES; i++) {
            uint8_t current_sample = sram_read(i);
            
            // Brutal Energy Gate: Ignore the 35-unit noise floor
            int16_t diff = (int16_t)current_sample - dynamic_dc;
            int16_t abs_diff = abs(diff);
            
            if (abs_diff > 35) { 
                sum_energy += abs_diff;
            }

            // Brutal ZCR Noise Gate (+- 35 units)
            if (current_sample > (dynamic_dc + 35)) {
                current_sign = 1;   
            } else if (current_sample < (dynamic_dc - 35)) {
                current_sign = -1;  
            }

            if (current_sign != prev_sign) {
                zcr_count++;
                prev_sign = current_sign;
            }
        }

        float live_energy = (float)sum_energy / N_SAMPLES;
        float live_zcr = (float)zcr_count / N_SAMPLES;
		
//		// --- DEBUG DATA DUMP UART ---
//        uart_puts("Energy: ");
//        itoa((uint16_t)live_energy, num_buf, 10);
//        uart_puts(num_buf);
//        
//        uart_puts("  |  ZCR (x1000): ");
//        itoa((uint16_t)(live_zcr * 1000.0f), num_buf, 10);
//        uart_puts(num_buf);
//        uart_nl();
//        // -----------------------
        

        uart_puts("Energy: ");
        itoa((uint16_t)live_energy, num_buf, 10);
        uart_puts(num_buf);
        
        uart_puts("  |  ZCR (x1000): ");
        itoa((uint16_t)(live_zcr * 1000.0f), num_buf, 10);
        uart_puts(num_buf);
        uart_nl();

        // --- 4. CLASSIFICATION STATE ---
        float min_distance = 9999999.0;
        uint8_t best_match = 0;

        for (uint8_t w = 0; w < N_WORDS; w++) {
            float temp_energy = pgm_read_float(&(word_templates[w][0]));
            float temp_zcr = pgm_read_float(&(word_templates[w][1]));

            float d_energy = live_energy - temp_energy;
            float d_zcr = live_zcr - temp_zcr;
            
            float scaled_zcr = d_zcr * 100.0f;
            float distance_sq = (d_energy * d_energy) + (scaled_zcr * scaled_zcr);

            if (distance_sq < min_distance) {
                min_distance = distance_sq;
                best_match = w;
            }
        }

        // --- 5. OUTPUT STATE ---
        ShiftOut(1 << best_match);

        char word_buf[8];
        strcpy_P(word_buf, (PGM_P)pgm_read_word(&word_names[best_match]));

        lcd_clear();
        lcd_goto(0, 0);
        lcd_print("Recognized Word:");
        lcd_goto(1, 0);
        lcd_print(word_buf);

        uart_puts("Result: ");
        uart_puts(word_buf);
        uart_nl();
        
        // Hold result on screen and LED for exactly 5 seconds
        for (uint8_t i = 0; i < 5; i++) {
            _delay_ms(1000); 
        }
    }
}