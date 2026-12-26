#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>

using APVTS = juce::AudioProcessorValueTreeState;
using Coefs = juce::dsp::IIR::ArrayCoefficients<float>;
using Band  = juce::dsp::ProcessorDuplicator<juce::dsp::IIR::Filter<float>, juce::dsp::IIR::Coefficients<float>>;

static APVTS::ParameterLayout createLayout()
{
    APVTS::ParameterLayout l;
    auto f = [&l] (const char* id, const char* name, float lo, float hi, float def) {
        l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { id, 1 }, name, lo, hi, def)); };
    auto b = [&l] (const char* id, const char* name) {
        l.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { id, 1 }, name, true)); };

    f ("in", "Input Gain (dB)", -24, 24, 0);
    b ("satOn", "Saturation ON");   f ("sat", "Saturation %", 0, 100, 20);
    f ("low", "Low 100 Hz (dB)", -12, 12, 0);
    f ("lowMid", "Low Mid 400 Hz (dB)", -12, 12, 0);
    f ("highMid", "High Mid 2.5 kHz (dB)", -12, 12, 0);
    f ("high", "High 8 kHz (dB)", -12, 12, 0);
    b ("compOn", "Compressor ON");
    f ("thr", "Comp Threshold (dB)", -60, 0, -24);
    f ("ratio", "Comp Ratio", 1, 20, 3);
    f ("att", "Comp Attack (ms)", 0.1f, 100, 10);
    f ("rel", "Comp Release (ms)", 10, 1000, 120);
    f ("makeup", "Makeup Gain (dB)", 0, 24, 3);
    b ("choOn", "Chorus ON");       f ("cho", "Chorus Depth %", 0, 100, 40);
    b ("dlyOn", "Delay ON");        f ("dly", "Delay Mix %", 0, 100, 15);
    b ("revOn", "Reverb ON");       f ("rev", "Reverb Mix %", 0, 100, 20);
    f ("room", "Room Size %", 0, 100, 40);
    b ("widOn", "Stereo Width ON"); f ("wid", "Width %", 0, 200, 120);
    b ("limOn", "Limiter ON");      f ("ceil", "Limiter Threshold (dB)", -12, 0, -0.5f);
    f ("out", "Output Gain (dB)", -24, 24, 0);
    return l;
}

class FelinoProcessor : public juce::AudioProcessor
{
public:
    FelinoProcessor()
        : AudioProcessor (BusesProperties().withInput ("Input", juce::AudioChannelSet::stereo(), true)
                                           .withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
          params (*this, nullptr, "STATE", createLayout()) {}

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        auto out = l.getMainOutputChannelSet();
        return out == l.getMainInputChannelSet()
            && (out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo());
    }

    void prepareToPlay (double sr, int block) override
    {
        rate = sr;
        juce::dsp::ProcessSpec spec { sr, (juce::uint32) block, (juce::uint32) getTotalNumOutputChannels() };
        updateEq();
        for (auto& band : eq) band.prepare (spec);
        comp.prepare (spec);  limiter.prepare (spec);
        chorus.prepare (spec); reverb.prepare (spec);
        delay.setMaximumDelayInSamples ((int) (sr * 2.0));
        delay.prepare (spec);
        for (auto* g : { &inGain, &makeup, &outGain }) { g->setRampDurationSeconds (0.02); g->prepare (spec); }
    }
    void releaseResources() override {}

    void processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        juce::dsp::AudioBlock<float> audio (buffer);
        juce::dsp::ProcessContextReplacing<float> ctx (audio);
        const int channels = buffer.getNumChannels(), samples = buffer.getNumSamples();

        inGain.setGainDecibels (value ("in"));
        inGain.process (ctx);

        if (on ("satOn"))
        {
            const float amount = value ("sat") / 100.0f;
            for (int c = 0; c < channels; ++c)
            {
                auto* d = buffer.getWritePointer (c);
                for (int i = 0; i < samples; ++i)
                    d[i] += amount * (std::tanh (2.0f * d[i]) / 2.0f - d[i]);
            }
        }

        updateEq();
        for (auto& band : eq) band.process (ctx);

        if (on ("compOn"))
        {
            comp.setThreshold (value ("thr"));  comp.setRatio (value ("ratio"));
            comp.setAttack (value ("att"));     comp.setRelease (value ("rel"));
            comp.process (ctx);
            makeup.setGainDecibels (value ("makeup"));
            makeup.process (ctx);
        }

        if (on ("choOn"))
        {
            chorus.setRate (0.8f);  chorus.setCentreDelay (8.0f);
            chorus.setDepth (value ("cho") / 100.0f);
            chorus.setMix (0.3f);
            chorus.process (ctx);
        }

        if (on ("dlyOn"))
        {
            double bpm = 120.0;
            if (auto* head = getPlayHead())
                if (auto pos = head->getPosition())
                    bpm = pos->getBpm().orFallback (120.0);

            // Corchea con puntillo (1/8 D) = 0,75 tiempos
            const auto time = (float) juce::jlimit (1.0, rate * 2.0 - 1.0, rate * 45.0 / juce::jmax (20.0, bpm));
            const float mix = value ("dly") / 100.0f;
            for (int c = 0; c < channels; ++c)
            {
                auto* d = buffer.getWritePointer (c);
                for (int i = 0; i < samples; ++i)
                {
                    const float echo = delay.popSample (c, time);
                    delay.pushSample (c, d[i] + echo * 0.3f);
                    d[i] += echo * mix;
                }
            }
        }

        if (on ("revOn"))
        {
            juce::dsp::Reverb::Parameters p;
            const float mix = value ("rev") / 100.0f;
            p.roomSize = value ("room") / 100.0f;
            p.wetLevel = mix * 0.33f;
            p.dryLevel = (1.0f - mix) * 0.5f;
            reverb.setParameters (p);
            reverb.process (ctx);
        }

        if (on ("widOn") && channels == 2)
        {
            const float width = value ("wid") / 100.0f;
            auto* left = buffer.getWritePointer (0);
            auto* right = buffer.getWritePointer (1);
            for (int i = 0; i < samples; ++i)
            {
                const float mid = 0.5f * (left[i] + right[i]);
                const float side = 0.5f * (left[i] - right[i]) * width;
                left[i] = mid + side;
                right[i] = mid - side;
            }
        }

        outGain.setGainDecibels (value ("out"));
        outGain.process (ctx);

        if (on ("limOn"))
        {
            const float ceiling = value ("ceil");
            limiter.setThreshold (ceiling); limiter.setRatio (100.0f);
            limiter.setAttack (0.1f);       limiter.setRelease (50.0f);
            limiter.process (ctx);
            const float peak = juce::Decibels::decibelsToGain (ceiling);
            for (int c = 0; c < channels; ++c)
                juce::FloatVectorOperations::clip (buffer.getWritePointer (c), buffer.getReadPointer (c), -peak, peak, samples);
        }
    }

    juce::AudioProcessorEditor* createEditor() override { return new juce::GenericAudioProcessorEditor (*this); }
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Felino Fresh Vocal"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 5.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& data) override
    {
        if (auto xml = params.copyState().createXml())
            copyXmlToBinary (*xml, data);
    }
    void setStateInformation (const void* data, int size) override
    {
        if (auto xml = getXmlFromBinary (data, size))
            params.replaceState (juce::ValueTree::fromXml (*xml));
    }

private:
    float value (const char* id) const { return params.getRawParameterValue (id)->load(); }
    bool on (const char* id) const     { return value (id) > 0.5f; }
    float gain (const char* id) const  { return juce::Decibels::decibelsToGain (value (id)); }

    void updateEq()
    {
        *eq[0].state = Coefs::makeLowShelf  (rate, 100.0f,  0.707f, gain ("low"));
        *eq[1].state = Coefs::makePeakFilter (rate, 400.0f,  1.0f,   gain ("lowMid"));
        *eq[2].state = Coefs::makePeakFilter (rate, 2500.0f, 1.0f,   gain ("highMid"));
        *eq[3].state = Coefs::makeHighShelf (rate, 8000.0f, 0.707f, gain ("high"));
    }

    APVTS params;
    double rate = 44100.0;
    juce::dsp::Gain<float> inGain, makeup, outGain;
    std::array<Band, 4> eq;
    juce::dsp::Compressor<float> comp, limiter;
    juce::dsp::Chorus<float> chorus;
    juce::dsp::DelayLine<float> delay;
    juce::dsp::Reverb reverb;
};

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new FelinoProcessor(); }
