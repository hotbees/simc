#include <immintrin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

enum Field { Now, Swing, Ready, Rage, MS, OP, Proc, Rng, Damage, Last, Fields };
enum Action { Idle, Auto, Mortal, Overpower, Execute, Slam };
using State = std::array<int, Fields>;
constexpr int end_ms = 300000;
#include "scalar.hpp"

// Each row contains one field from eight independent fights. Comparisons
// produce all-one or all-zero lanes so they can also mask arithmetic.
struct V
{
  __m256i x;
  V() = default;
  V( int n ) : x( _mm256_set1_epi32( n ) ) {}
  V( __m256i v ) : x( v ) {}
  friend V operator+( V a, V b ) { return _mm256_add_epi32( a.x, b.x ); }
  friend V operator-( V a, V b ) { return _mm256_sub_epi32( a.x, b.x ); }
  friend V operator&( V a, V b ) { return _mm256_and_si256( a.x, b.x ); }
  friend V operator|( V a, V b ) { return _mm256_or_si256( a.x, b.x ); }
  friend V operator~( V a ) { return _mm256_xor_si256( a.x, V( -1 ).x ); }
  friend V operator>( V a, V b ) { return _mm256_cmpgt_epi32( a.x, b.x ); }
};
using Batch = std::array<V, Fields>;
V pick( V mask, V yes, V no ) { return _mm256_blendv_epi8( no.x, yes.x, mask.x ); }
V smaller( V a, V b ) { return _mm256_min_epi32( a.x, b.x ); }

template<bool skip_idle>
bool batch_step( Batch& s )
{
  const V t = smaller( s[ Swing ], s[ Ready ] );
  const V live = V( end_ms ) > t;
  if ( _mm256_testz_si256( live.x, live.x ) )
    return false;

  const V decision = live & ( s[ Swing ] > s[ Ready ] );
  const V swing = live & ~decision;
  s[ Now ] = pick( live, t, s[ Now ] );
  auto r = s[ Rng ].x;
  r = _mm256_xor_si256( r, _mm256_slli_epi32( r, 13 ) );
  r = _mm256_xor_si256( r, _mm256_srli_epi32( r, 17 ) );
  r = _mm256_xor_si256( r, _mm256_slli_epi32( r, 5 ) );
  const V crit = V( 64 ) > ( V( r ) & 255 );
  const V proc = swing & ( V( 0x2000 ) > ( V( r ) & 0xff00 ) );

  // Assign at most one action to each decision, in priority order.
  const V phase = t > 194999;
  const V rage = s[ Rage ];
  const V free_cast = s[ Proc ] > t;
  V execute = decision & ( free_cast | ( phase & ( rage > 40 ) ) );
  V remaining = decision & ~execute;
  const V mortal = remaining & ~phase & ~( s[ MS ] > t ) & ( rage > 29 );
  remaining = remaining & ~mortal;
  const V overpower = remaining & ~( s[ OP ] > t );
  remaining = remaining & ~overpower & ( rage > 19 );
  execute = execute | ( remaining & phase );
  const V slam = remaining & ~phase;
  const V cast = execute | mortal | overpower | slam;
  const V action = ( swing & Auto ) | ( execute & Execute ) | ( mortal & Mortal ) |
                   ( overpower & Overpower ) | ( slam & Slam );
  s[ Last ] = pick( live, action, s[ Last ] );

  const V spent = smaller( rage, 40 );
  const V cost = ( execute & ~free_cast & spent ) | ( mortal & 30 ) | ( slam & 20 );
  s[ Rage ] = smaller( 100, rage + ( swing & 20 ) - cost );
  s[ Swing ] = s[ Swing ] + ( swing & 3000 );
  s[ Rng ] = pick( cast | swing, r, s[ Rng ] );
  const V retry = skip_idle ? smaller( s[ Swing ], s[ OP ] ) : t + 250;
  s[ Ready ] = pick( decision, pick( cast, t + 1500, retry ), s[ Ready ] );
  s[ MS ] = pick( mortal, t + 6000, s[ MS ] );
  s[ OP ] = pick( overpower, t + 9000, s[ OP ] );
  s[ Proc ] = pick( proc, t + 10000, s[ Proc ] & ~execute );

  const V bonus = _mm256_mullo_epi32( pick( free_cast, 40, spent ).x, V( 5 ).x );
  const V hit = ( swing & 100 ) | ( execute & ( bonus + 200 ) ) | ( mortal & 350 ) |
                ( overpower & 200 ) | ( slam & 150 );
  s[ Damage ] = s[ Damage ] + hit + ( crit & hit );
  return true;
}

int seed( int i ) { return static_cast<int>( 2654435769u * ( i + 1 ) ); }
Batch init( int i )
{
  Batch s{};
  s[ Rage ] = 30;
  s[ Rng ] = _mm256_setr_epi32( seed( i ), seed( i+1 ), seed( i+2 ), seed( i+3 ),
                                seed( i+4 ), seed( i+5 ), seed( i+6 ), seed( i+7 ) );
  return s;
}
State init_one( int i )
{
  State s{};
  s[ Rage ] = 30;
  s[ Rng ] = seed( i );
  return s;
}

template<bool skip_idle>
void verify( bool stagger = false )
{
  int events = 0, steps = 0;
  int counts[ Slam + 1 ]{};
  for ( int i = 0; i < 1024; i += 8 )
  {
    auto batch = init( i );
    State refs[ 8 ];
    for ( int j = 0; j < 8; ++j )
      refs[ j ] = init_one( i + j );
    if ( stagger )
    {
      // Exercise unequal clocks, same-time events and early lane completion.
      alignas(32) int offsets[8] = { 0, 250, 500, 750, 1000, 1250, 1500, 1750 };
      batch[ Swing ] = _mm256_load_si256( reinterpret_cast<const __m256i*>( offsets ) );
      for ( int j = 0; j < 8; ++j ) refs[j][ Swing ] = offsets[j];
    }
    for ( ;; )
    {
      int active = 0;
      for ( auto& s : refs )
        if ( scalar_step<skip_idle>( s ) )
        {
          ++active;
          ++counts[ s[ Last ] ];
        }
      if ( batch_step<skip_idle>( batch ) != ( active != 0 ) )
        std::abort();
      for ( int f = 0; f < Fields; ++f )
      {
        alignas(32) int lanes[ 8 ];
        _mm256_store_si256( reinterpret_cast<__m256i*>( lanes ), batch[ f ].x );
        for ( int j = 0; j < 8; ++j )
          if ( lanes[ j ] != refs[ j ][ f ] )
          {
            std::fprintf( stderr, "Fight %d time %d field %d: got %d expected %d\n",
                          i+j, refs[j][Now], f, lanes[j], refs[j][f] );
            std::exit( 1 );
          }
      }
      if ( !active ) break;
      events += active;
      ++steps;
    }
    if constexpr ( skip_idle )
    {
      for ( int j = 0; j < 8; ++j )
      {
        auto poll = init_one( i + j );
        if ( stagger ) poll[ Swing ] = j * 250;
        while ( scalar_step<false>( poll ) ) {}
        for ( Field f : { Swing, Rage, MS, OP, Proc, Rng, Damage } )
          if ( poll[f] != refs[j][f] ) std::abort();
      }
    }
  }
  for ( int n : counts ) if ( !n ) std::abort();
  std::printf( "%s: 1024 fights verified, %d events, %.2f%% active lanes\n", stagger ? "Staggered" : "Standard", events, 100.0 * events / ( steps * 8 ) );
  std::printf( "Idle %d Auto %d Mortal %d Overpower %d Execute %d Slam %d\n",
               counts[0], counts[1], counts[2], counts[3], counts[4], counts[5] );
}

constexpr int fights = 32768;
template<bool vectorized, bool skip_idle>
std::uint64_t simulate( int start )
{
  std::uint64_t total = 0;
  if constexpr ( vectorized )
  {
    for ( int i = start; i < start + fights; i += 8 )
    {
      auto batch = init( i );
      while ( batch_step<skip_idle>( batch ) ) {}
      alignas(32) int values[8];
      _mm256_store_si256( reinterpret_cast<__m256i*>( values ), batch[ Damage ].x );
      for ( int v : values ) total += v;
    }
  }
  else
  {
    for ( int i = start; i < start + fights; ++i )
    {
      auto s = init_one( i );
      while ( scalar_step<skip_idle>( s ) ) {}
      total += s[ Damage ];
    }
  }
  return total;
}

template<bool skip_idle>
void benchmark()
{
  std::puts( skip_idle ? "Jump to next relevant deadline" : "Poll every 250 ms while idle" );
  verify<skip_idle>();
  verify<skip_idle>( true );
  using clock = std::chrono::steady_clock;
  double seconds[2][7]{};
  for ( int trial = 0; trial < 8; ++trial )
  {
    std::uint64_t checksum[2]{};
    for ( int k = 0; k < 2; ++k )
    {
      int mode = k ^ ( trial & 1 );
      const auto begin = clock::now();
      checksum[mode] = mode ? simulate<true, skip_idle>( trial * fights ) : simulate<false, skip_idle>( trial * fights );
      const auto elapsed = std::chrono::duration<double>( clock::now() - begin ).count();
      if ( trial ) seconds[mode][trial-1] = elapsed;
    }
    if ( checksum[0] != checksum[1] ) std::abort();
    std::printf( "Trial %d checksum %llu\n", trial, static_cast<unsigned long long>( checksum[0] ) );
  }
  for ( auto& samples : seconds ) std::sort( samples, samples + 7 );
  std::printf( "Median fights/s: scalar %.0f, AVX2 %.0f, ratio %.3fx\n",
               fights / seconds[0][3], fights / seconds[1][3], seconds[0][3] / seconds[1][3] );
}

int main()
{
  benchmark<false>();
  benchmark<true>();
}
